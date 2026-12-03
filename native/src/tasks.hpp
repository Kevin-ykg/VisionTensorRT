#pragma once
#include "tasks/DetectionTask.hpp"
#include "tasks/ClassificationTask.hpp"
#include "tasks/SegmentationTask.hpp"
#include "tasks/PoseTask.hpp"
#include "tasks/ObbTask.hpp"

namespace vision
{
    /// 依据 ABI task 编号创建独立任务类；构造成功即完成 Initialize，所有权转交 TaskHandle。
    inline std::unique_ptr<YoloTask> CreateTask(const wchar_t *path, const wchar_t *runtime,
                                                const VtConfig &config)
    {
        switch (config.task)
        {
        case 0:
            return std::make_unique<DetectionTask>(path, runtime, config);
        case 1:
            return std::make_unique<ClassificationTask>(path, runtime, config);
        case 2:
            return std::make_unique<SegmentationTask>(path, runtime, config);
        case 3:
            return std::make_unique<PoseTask>(path, runtime, config);
        case 4:
            return std::make_unique<ObbTask>(path, runtime, config);
        default:
            throw std::invalid_argument("Unknown task");
        }
    }
} // namespace vision
