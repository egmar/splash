#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace splash::engine {

// Whether a prefill command's MoE work may run on the Neural Engine beside the
// GPU (ops::AneMoe): never; where a start picks it from the Mac's memory and
// its plan — the model's blocks keep 8 experts of 1,024 packed rows on a Mac of
// 32 GB or more, and none where the plan cannot hold a requested context beside
// them; or the defaults regardless of memory (On, `--ane-moe on`); or the experts
// and rows a caller gives, as a dev tool does.
struct AneMoeSetting final {
  enum class Mode : uint8_t { Off, Auto, On, Given };
  Mode mode = Mode::Off;
  // The copies each block keeps and the packed rows each holds (Given).
  uint32_t perBlock = 0, rowsPerCopy = 0;

  // The setting of splash serve's --ane-moe on|off (Auto when it is not said)
  // and a dev tool's --ane-moe-experts and --ane-moe-capacity, which together
  // are Given. Throws std::invalid_argument for one of the two without the
  // other, or for off with them.
  [[nodiscard]] static AneMoeSetting fromGiven(std::optional<bool> enabled, std::optional<uint32_t> copies,
                                               std::optional<uint32_t> rows) {
    if (copies.has_value() != rows.has_value())
      throw std::invalid_argument("--ane-moe-experts and --ane-moe-capacity go together");
    if (enabled == false && copies) throw std::invalid_argument("--ane-moe off takes no experts or capacity");
    if (copies) return {Mode::Given, *copies, *rows};
    if (enabled == false) return {Mode::Off, 0, 0};
    if (enabled == true) return {Mode::On, 0, 0};
    return {Mode::Auto, 0, 0};
  }
};

// The prefill MoE's Neural Engine split as /status reports it (ops::AneMoe):
// whether it runs, the experts each block keeps and their packed rows, the
// memory it holds, and what it ran.
struct AneMoeSnapshot {
  enum class State : uint8_t { Off, Split, Stopped };
  State state = State::Off;
  // Why it stopped serving, or why the start took none.
  std::string reason;
  // Each block's copies the engine holds, the rows each holds, and the blocks
  // it holds them of (ops::AneMoe::Plan).
  uint32_t perBlock = 0, rowsPerCopy = 0, blocks = 0;
  // The rows each step's expert outputs hold for its join
  // (ops::AneMoe::regionRows).
  uint32_t joinRows = 0;
  // What it allocated, and what it ran (ops::AneMoe::Served): its commands,
  // their evaluations, and the routes it held of the ones they routed.
  uint64_t allocatedBytes = 0;
  uint64_t commands = 0, evaluations = 0, routes = 0;
  uint64_t taken = 0;
};

} // namespace splash::engine
