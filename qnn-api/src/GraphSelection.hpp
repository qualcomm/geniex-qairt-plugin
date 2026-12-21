// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause
//
// Picks which graphs of a multi-context-length context binary to load.

#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace qnn_graph_selection {

// Context length encoded in an AI Hub graph name, e.g. 4096 for "token_ar1_cl4096_1_of_4";
// 0 when the name carries none.
inline size_t contextLength(const std::string& name) {
  const size_t at = name.find("_cl");
  if (at == std::string::npos) return 0;
  size_t value = 0;
  for (size_t i = at + 3; i < name.size() && name[i] >= '0' && name[i] <= '9'; ++i) {
    value = value * 10 + static_cast<size_t>(name[i] - '0');
  }
  return value;
}

// Which graphs a context of maxLength needs: every graph up to the smallest context-length
// variant >= maxLength, plus graphs without a context length. Returns an empty vector when
// every graph is needed (maxLength is 0, exceeds every variant, or nothing would be dropped).
inline std::vector<bool> graphsToKeep(const std::vector<std::string>& names, size_t maxLength) {
  if (maxLength == 0) return {};
  size_t limit = 0;
  for (const auto& name : names) {
    const size_t cl = contextLength(name);
    if (cl >= maxLength && (limit == 0 || cl < limit)) limit = cl;
  }
  if (limit == 0) return {};
  std::vector<bool> keep(names.size());
  bool dropsAny = false;
  for (size_t i = 0; i < names.size(); ++i) {
    const size_t cl = contextLength(names[i]);
    keep[i]         = cl == 0 || cl <= limit;
    dropsAny        = dropsAny || !keep[i];
  }
  if (!dropsAny) return {};
  return keep;
}

}  // namespace qnn_graph_selection
