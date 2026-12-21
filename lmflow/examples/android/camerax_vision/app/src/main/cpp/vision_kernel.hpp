#pragma once

namespace lmflow_camerax {

// Registers CameraVisionKernel with the LMFlow static kernel registry once.
// Safe to call from multiple threads or across repeated engine creations.
void RegisterCameraVisionKernels();

}  // namespace lmflow_camerax
