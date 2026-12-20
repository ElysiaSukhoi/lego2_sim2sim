// 按 MuJoCo 物理步运行 Lego2 平地与固定中央坑，用于本地验收。
// MJCF 提供机器人、IMU 和执行器。历史和模型加载复用 rl_sar。

#include "inference_runtime.hpp"
#include "observation_buffer.hpp"

#include <mujoco/mujoco.h>

static_assert(mjVERSION_HEADER == LEGO2_MUJOCO_HEADER_VERSION,
              "Lego2 target was compiled against unexpected MuJoCo headers");

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
constexpr std::array<const char*, 12> joint_names{
    "LF_HFE", "LF_KFE", "RF_HFE", "RF_KFE", "LH_HFE", "LH_KFE", "RH_HFE", "RH_KFE",
    "LF_Wheel", "RF_Wheel", "LH_Wheel", "RH_Wheel"};
constexpr std::size_t leg_count = 8;
constexpr int decimation = 4;  // 5 ms 物理步，每 20 ms 更新一次策略目标。
constexpr int flat_policy_steps = 250;
constexpr float vx_command = 0.5f;  // m/s，沿用 v4 固定速度评估值。

int Named(const mjModel& model, int type, const std::string& name)
{
    const int id = mj_name2id(&model, type, name.c_str());
    if (id < 0)
        throw std::runtime_error("Missing MJCF name: " + name);
    return id;
}

struct Joint
{
    int qpos;
    int qvel;
    int actuator;
    mjtNum initial_pos;
};

std::array<Joint, joint_names.size()> BindJoints(const mjModel& model, const mjData& data)
{
    std::array<Joint, joint_names.size()> joints{};
    for (std::size_t i = 0; i < joints.size(); ++i)
    {
        const std::string name = std::string("robot/") + joint_names[i];
        const int id = Named(model, mjOBJ_JOINT, name);
        const int actuator = Named(model, mjOBJ_ACTUATOR, name);
        const mjtNum limit = i < leg_count ? 150.0 : 65.0;  // N·m。
        if (model.jnt_type[id] != mjJNT_HINGE ||
            model.actuator_trntype[actuator] != mjTRN_JOINT ||
            model.actuator_trnid[2 * actuator] != id ||
            !model.actuator_forcelimited[actuator] ||
            model.actuator_forcerange[2 * actuator] != -limit ||
            model.actuator_forcerange[2 * actuator + 1] != limit)
            throw std::runtime_error("Unexpected actuator mapping or limit: " + name);
        const int qpos = model.jnt_qposadr[id];
        joints[i] = {qpos, model.jnt_dofadr[id], actuator, data.qpos[qpos]};
    }
    return joints;
}

// 只将四项本体量放进历史缓冲。位置观测只取腿，速度包含腿和轮。
std::vector<float> ReadProprioception(const mjData& data, int gyro, const mjtNum* quat,
                                      const std::array<Joint, joint_names.size()>& joints)
{
    std::vector<float> values;
    values.reserve(26);
    for (int i = 0; i < 3; ++i)
        values.push_back(float(data.sensordata[gyro + i] * 0.25));
    mjtNum inverse[4], gravity[3];
    const mjtNum world_gravity[3]{0, 0, -1};
    mju_negQuat(inverse, quat);
    mju_rotVecQuat(gravity, world_gravity, inverse);
    values.insert(values.end(), gravity, gravity + 3);
    for (std::size_t i = 0; i < leg_count; ++i)
        values.push_back(float(data.qpos[joints[i].qpos] - joints[i].initial_pos));
    for (const auto& joint : joints)
        values.push_back(float(data.qvel[joint.qvel] * 0.05));
    return values;
}

// 抗扰选项只在本地评估入口显式启用，延迟单位为策略步（20 ms）。
struct Stress
{
    mjtNum friction;
    int observation_steps;
    int action_steps;
};

struct Evaluation
{
    std::array<int, 4> wheels;
    int pit_key;
    const Stress* stress;
};

// 复位时用该回合初始样本填满队列，延迟为零时立即返回本步样本。
std::vector<float> DelaySample(std::deque<std::vector<float>>& queue,
                               const std::vector<float>& sample)
{
    queue.push_back(sample);
    auto ready = std::move(queue.front());
    queue.pop_front();
    return ready;
}

bool RecordFrame(const mjModel& model, const mjData& data, const Evaluation& eval, int tick)
{
    // 坑场景以世界坐标(-5,0)为坑中心，z=0为台面。
    const bool in_pit = eval.pit_key >= 0;
    const mjtNum* root = data.qpos;
    const mjtNum* q = root + 3;
    const mjtNum upright = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]);
    bool at_boundary = std::max(std::abs(root[0] + 5), std::abs(root[1])) >= 4;
    std::array<mjtNum, 4> best_force{};
    std::array<std::array<mjtNum, 5>, 4> support{};
    bool nonfoot = false;
    std::array<mjtNum, 4> support_force{};
    std::array<mjtNum, 4> tangential_speed{-1, -1, -1, -1};
    std::vector<mjtNum> jacobian(eval.stress ? 3 * model.nv : 0);
    for (int i = 0; i < data.ncon; ++i)
    {
        const auto& contact = data.contact[i];
        const int geom0 = contact.geom[0], geom1 = contact.geom[1];
        const auto is_terrain = [&](int geom)
        {
            const char* name = mj_id2name(&model, mjOBJ_GEOM, geom);
            return name && (in_pit ? std::strncmp(name, "pit_ground_", 11) == 0
                                   : std::strcmp(name, "terrain") == 0);
        };
        const bool terrain_first = is_terrain(geom0);
        if (terrain_first == is_terrain(geom1))
            continue;
        const int robot_geom = terrain_first ? geom1 : geom0;
        const auto wheel = std::find(eval.wheels.begin(), eval.wheels.end(), robot_geom);
        mjtNum local_force[6]{}, world_force[3]{};
        mj_contactForce(&model, &data, i, local_force);
        mju_mulMatTVec(world_force, contact.frame, local_force, 3, 3);
        const mjtNum force = mju_norm3(world_force);
        if (wheel == eval.wheels.end())
        {
            nonfoot |= force > 1.0;
            continue;
        }
        const auto index = static_cast<std::size_t>(wheel - eval.wheels.begin());
        const mjtNum wheel_normal_z = (terrain_first ? -1.0 : 1.0) * contact.frame[2];
        if (eval.stress && std::abs(contact.friction[0] - eval.stress->friction) > 1e-10)
            throw std::runtime_error("Unexpected effective wheel sliding friction");
        if (eval.stress && wheel_normal_z < -0.5 && std::abs(world_force[2]) > 1 &&
            force > support_force[index])
        {
            // 取每轮最强承重接触，求接触点对静止地形的切向速度（含轮自转）。
            support_force[index] = force;
            mjtNum velocity[3], tangent[3];
            mj_jac(&model, &data, jacobian.data(), nullptr, contact.pos,
                   model.geom_bodyid[robot_geom]);
            mju_mulMatVec(velocity, jacobian.data(), data.qvel, 3, model.nv);
            mju_addScl3(tangent, velocity, contact.frame, -mju_dot3(velocity, contact.frame));
            tangential_speed[index] = mju_norm3(tangent);
        }
        if (force > best_force[index])
        {
            best_force[index] = force;
            // MJLab传感器按轮子→地形定义法向，接触力判定只用z幅值。
            support[index] = {contact.pos[0], contact.pos[1], contact.pos[2],
                              wheel_normal_z,
                              std::abs(world_force[2])};
        }
    }

    std::cout << "frame " << tick;
    for (int i = 0; i < model.nq; ++i)
        std::cout << ' ' << data.qpos[i];
    for (int i = 0; i < model.nv; ++i)
        std::cout << ' ' << data.qvel[i];
    for (std::size_t i = 0; i < eval.wheels.size(); ++i)
    {
        const int geom = eval.wheels[i];
        const mjtNum* center = data.geom_xpos + 3 * geom;
        const mjtNum* mat = data.geom_xmat + 9 * geom;
        const mjtNum* size = model.geom_size + 3 * geom;
        for (int axis = 0; axis < 3; ++axis)
        {
            const mjtNum a = mat[3 * axis + 2];
            const mjtNum extent = size[0] * std::sqrt(std::max(0.0, 1.0 - a * a))
                                  + size[1] * std::abs(a);
            const mjtNum offset = axis == 0 ? 5 : 0;
            if (axis < 2)
                at_boundary |= std::abs(center[axis] + offset) + extent >= 4.9;
            std::cout << ' ' << center[axis] << ' ' << extent;
        }
        for (mjtNum value : support[i])
            std::cout << ' ' << value;
    }
    const bool fell = upright < std::cos(70.0 * mjPI / 180.0);
    const bool boundary = in_pit && tick > 2 && at_boundary;
    std::cout << ' ' << nonfoot << ' ' << fell << ' ' << boundary << '\n';
    if (eval.stress)
    {
        std::cout << "slip " << tick;
        for (mjtNum value : tangential_speed)
            std::cout << ' ' << value;
        std::cout << '\n';
    }
    return fell || boundary;
}

// 用真实复位帧回填历史，并与训练一样按动作周期更新航向反馈和上一动作。
std::array<mjtNum, 3> RunEpisode(const mjModel& model, mjData& data,
                               InferenceRuntime::Model& policy, int episode,
                               const Evaluation* eval = nullptr)
{
    mj_resetDataKeyframe(&model, &data, Named(model, mjOBJ_KEY, "init_state"));
    mj_forward(&model, &data);
    const auto joints = BindJoints(model, data);
    const bool in_pit = eval && eval->pit_key >= 0;
    if (in_pit)
    {
        mj_resetDataKeyframe(&model, &data, eval->pit_key);
        mj_forward(&model, &data);
    }
    if (eval)
        RecordFrame(model, data, *eval, 0);
    const int policy_steps = in_pit ? 1000 : flat_policy_steps;
    const int base = Named(model, mjOBJ_BODY, "robot/base");
    const int gyro_sensor = Named(model, mjOBJ_SENSOR, "robot/imu_ang_vel");
    if (model.sensor_type[gyro_sensor] != mjSENS_GYRO || model.sensor_dim[gyro_sensor] != 3)
        throw std::runtime_error("Expected a 3-axis body gyro");
    const int gyro = model.sensor_adr[gyro_sensor];
    const mjtNum* quat = data.xquat + 4 * base;
    const mjtNum* pos = data.xpos + 3 * base;
    ObservationBuffer history(1, {3, 3, 8, 12}, 5, "term");
    const auto read_sensors = [&]()
    {
        auto sensor = ReadProprioception(data, gyro, quat, joints);
        const mjtNum forward[3]{1, 0, 0};
        mjtNum forward_world[3];
        mju_rotVecQuat(forward_world, forward, quat);
        const mjtNum yaw = std::atan2(forward_world[1], forward_world[0]);
        sensor.push_back(float(std::clamp(-0.5 * yaw, -0.5, 0.5)));
        return sensor;
    };
    auto reset_sensor = read_sensors();
    const auto* stress = eval ? eval->stress : nullptr;
    std::deque<std::vector<float>> sensor_queue(stress ? stress->observation_steps : 0,
                                               reset_sensor);
    reset_sensor.pop_back();  // 航向反馈与本体历史分开拼接。
    history.reset({0}, reset_sensor);
    std::vector<float> previous_action(joints.size(), 0.0f);
    std::deque<std::vector<float>> action_queue(stress ? stress->action_steps : 0,
                                               previous_action);
    mjtNum minimum_height = pos[2];
    for (int tick = 0; tick < policy_steps; ++tick)
    {
        auto sensed = DelaySample(sensor_queue, read_sensors());
        const float yaw_command = sensed.back();
        sensed.pop_back();
        history.insert(sensed);
        auto obs = history.get_obs_vec({4, 3, 2, 1, 0});
        obs.insert(obs.end(), previous_action.begin(), previous_action.end());
        obs.push_back(vx_command);
        obs.push_back(yaw_command);
        if (obs.size() != 144 || !std::all_of(obs.begin(), obs.end(), [](float x)
                 { return std::isfinite(x); }))
            throw std::runtime_error("Invalid Lego2 observation");
        previous_action = policy.forward({obs});
        if (previous_action.size() != joints.size() ||
            !std::all_of(previous_action.begin(), previous_action.end(), [](float x)
                 { return std::isfinite(x); }))
            throw std::runtime_error("Invalid Lego2 actor output");
        // actor 的上一动作仍是上一帧推理值，执行端单独延迟目标。
        const auto applied_action = DelaySample(action_queue, previous_action);
        for (std::size_t i = 0; i < joints.size(); ++i)
        {
            const auto& joint = joints[i];
            // native actuator 的 ctrl 单位分别为 rad 和 rad/s。
            data.ctrl[joint.actuator] = i < leg_count
                ? joint.initial_pos + 0.45 * applied_action[i]
                : 5.0 * applied_action[i];
        }
        if (eval && tick == 0)
        {
            std::cout << "initial_policy";
            for (float value : obs)
                std::cout << ' ' << value;
            for (float value : previous_action)
                std::cout << ' ' << value;
            std::cout << '\n';
        }
        if (!eval && episode == 0)
        {
            // 保存推理前的原生状态，供独立重建观测和核对每次策略推理。
            std::cout << "state " << tick;
            for (int i = 0; i < model.nq; ++i)
                std::cout << ' ' << data.qpos[i];
            for (int i = 0; i < model.nv; ++i)
                std::cout << ' ' << data.qvel[i];
            for (int i = 0; i < 3; ++i)
                std::cout << ' ' << data.sensordata[gyro + i];
            std::cout << '\n';
            std::cout << "sample " << tick;
            for (float x : obs)
                std::cout << ' ' << x;
            for (float x : previous_action)
                std::cout << ' ' << x;
            std::cout << '\n';
            std::cout << "target " << tick;
            for (int i = 0; i < model.nu; ++i)
                std::cout << ' ' << data.ctrl[i];
            std::cout << '\n';
        }
        for (int substep = 0; substep < decimation; ++substep)
            mj_step(&model, &data);
        mj_forward(&model, &data);
        if (eval)
        {
            if (!std::isfinite(pos[2]))
                throw std::runtime_error("Non-finite simulation state");
            if (RecordFrame(model, data, *eval, tick + 1))
                break;
            continue;
        }
        if (!std::isfinite(pos[2]) || pos[2] < 0.18)
            throw std::runtime_error("Lego2 fell or produced non-finite state");
        minimum_height = std::min(minimum_height, pos[2]);
    }
    if (eval)
        return {pos[0], pos[1], pos[2]};
    if (std::abs(data.time - 5.0) > 1e-8 || pos[0] <= 0)
        throw std::runtime_error("Unexpected simulated duration or forward displacement");
    std::cout << "episode=" << episode << " time=" << data.time
              << " inferences=" << policy_steps << " x=" << pos[0] << " y=" << pos[1]
              << " min_base_z=" << minimum_height << '\n';
    return {pos[0], pos[1], minimum_height};
}
}  // namespace

int main(int argc, char** argv)
{
    const bool stress_mode = argc >= 7 && std::strcmp(argv[argc - 4], "--stress") == 0;
    const int positional = argc - (stress_mode ? 4 : 0);
    if (positional != 3 && positional != 4)
    {
        std::cerr << "Usage: lego2_sim2sim scene.xml policy.onnx [pit_reset_key]"
                     " [--stress wheel_mu observation_steps action_steps]\n";
        return 2;
    }
    try
    {
        Stress stress{};
        if (stress_mode)
        {
            std::size_t mu_end = 0, obs_end = 0, act_end = 0;
            stress = {std::stod(argv[positional + 1], &mu_end),
                      std::stoi(argv[positional + 2], &obs_end),
                      std::stoi(argv[positional + 3], &act_end)};
            if (mu_end != std::strlen(argv[positional + 1]) ||
                obs_end != std::strlen(argv[positional + 2]) ||
                act_end != std::strlen(argv[positional + 3]) ||
                !std::isfinite(stress.friction) || stress.friction <= 0 ||
                stress.observation_steps < 0 || stress.observation_steps > flat_policy_steps ||
                stress.action_steps < 0 || stress.action_steps > flat_policy_steps)
                throw std::runtime_error("Invalid stress parameters");
        }
        if (mj_version() != mjVERSION_HEADER)
            throw std::runtime_error("MuJoCo runtime version does not match the target headers");
        char error[1024]{};
        const std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
            mj_loadXML(argv[1], nullptr, error, sizeof(error)), mj_deleteModel);
        if (!model)
            throw std::runtime_error(error);
        if (model->nu != 12 || std::abs(model->opt.timestep - 0.005) > 1e-9)
            throw std::runtime_error("Expected 12 actuators and a 5 ms physics timestep");
        const std::unique_ptr<mjData, decltype(&mj_deleteData)> data(
            mj_makeData(model.get()), mj_deleteData);
        if (!data)
            throw std::runtime_error("Could not allocate MuJoCo data");
        auto policy = InferenceRuntime::ModelFactory::load_model(argv[2]);
        if (!policy)
            throw std::runtime_error("Could not load the Lego2 policy");
        // 3.2.7 的 nativeccd 是启用位，3.11.0 用禁用位表示相反状态。
#if LEGO2_MUJOCO_HEADER_VERSION == 327
        const bool native_ccd = model->opt.enableflags & mjENBL_NATIVECCD;
#else
        const bool native_ccd = !(model->opt.disableflags & mjDSBL_NATIVECCD);
#endif
        std::cout << "mujoco=" << mj_versionString()
                  << " nativeccd=" << (native_ccd ? "enable" : "disable") << '\n';
        std::cout << std::setprecision(10);
        if (positional == 4 || stress_mode)
        {
            const Evaluation eval{
                {Named(*model, mjOBJ_GEOM, "robot/RF_foot_collision"),
                 Named(*model, mjOBJ_GEOM, "robot/LF_foot_collision"),
                 Named(*model, mjOBJ_GEOM, "robot/RH_foot_collision"),
                 Named(*model, mjOBJ_GEOM, "robot/LH_foot_collision")},
                positional == 4 ? Named(*model, mjOBJ_KEY, argv[3]) : -1,
                stress_mode ? &stress : nullptr,
            };
            if (stress_mode)
            {
                for (const int geom : eval.wheels)
                    model->geom_friction[3 * geom] = stress.friction;
                std::cout << "stress " << stress.friction << ' ' << stress.observation_steps
                          << ' ' << stress.action_steps << '\n';
            }
            RunEpisode(*model, *data, *policy, 0, &eval);
            return 0;
        }
        const auto first = RunEpisode(*model, *data, *policy, 0);
        const auto second = RunEpisode(*model, *data, *policy, 1);
        if (first != second)
            throw std::runtime_error("Repeated reset did not reproduce the trajectory");
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
