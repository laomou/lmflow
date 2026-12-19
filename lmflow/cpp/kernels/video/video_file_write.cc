#include <cstdint>
#include <fstream>
#include <string>


#ifdef LMFLOW_KERNEL_PLUGIN
#include "lmflow/plugin.hpp"
#else
#include "lmflow/flow.hpp"
#endif

namespace {
class VideoFileWriteKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BYTES);
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    const char* path = nullptr;
    if (cc.RequireOption("path", &path) != LMFLOW_OK || !path || !*path)
      return cc.Fail("options.path is required for VideoFileWrite");
    path_ = path;
    const bool append = cc.OptionBool("append", false);
    if (output_.is_open()) output_.close();
    output_.clear();
    output_.open(path_, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if (!output_)
      return cc.Fail(("VideoFileWrite: cannot open file for writing: " + path_).c_str());
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet packet = cc.TakeInput(0);
    const void* data = nullptr;
    size_t size = 0;
    if (!packet.AsBytes(&data, &size))
      return cc.Fail("VideoFileWrite input must be a BYTES packet");
    if (size != 0)
      output_.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!output_) return cc.Fail("VideoFileWrite: failed to write output file");
    cc.CounterAdd("video.bytes_written", static_cast<int64_t>(size));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& cc) override {
    if (!output_.is_open()) return lmflow::Status::Ok();
    output_.flush();
    const bool flushed = static_cast<bool>(output_);
    output_.close();
    const bool closed = static_cast<bool>(output_);
    if (!flushed)
      return cc.Fail("VideoFileWrite: failed to flush output file");
    if (!closed)
      return cc.Fail("VideoFileWrite: failed to close output file");
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context& cc) override {
    if (!output_.is_open()) return lmflow::Status::Ok();
    output_.close();
    if (!output_) return cc.Fail("VideoFileWrite: failed to close output file");
    return lmflow::Status::Ok();
  }

 private:
  std::string path_;
  std::ofstream output_;
};
}  // namespace

namespace {
lmflow::KernelRegistration<VideoFileWriteKernel> g_register_VideoFileWriteKernel("VideoFileWrite");
}  // namespace
