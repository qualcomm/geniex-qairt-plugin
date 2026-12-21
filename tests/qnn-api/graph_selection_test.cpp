// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "GraphSelection.hpp"

using qnn_graph_selection::contextLength;
using qnn_graph_selection::graphsToKeep;

namespace {
// The layout of AI Hub's Qwen3-4B-Instruct-2507 part 1: two AR widths at five context lengths.
std::vector<std::string> tenGraphPart() {
  std::vector<std::string> names;
  for (const char* ar : {"prompt_ar128", "token_ar1"}) {
    for (const char* cl : {"512", "1024", "2048", "3072", "4096"}) {
      names.push_back(std::string(ar) + "_cl" + cl + "_1_of_4");
    }
  }
  return names;
}

std::vector<std::string> kept(const std::vector<std::string>& names, const std::vector<bool>& keep) {
  std::vector<std::string> out;
  for (size_t i = 0; i < names.size(); ++i) {
    if (keep[i]) out.push_back(names[i]);
  }
  return out;
}
}  // namespace

TEST(GraphSelection, ReadsContextLengthFromName) {
  EXPECT_EQ(contextLength("token_ar1_cl4096_1_of_4"), 4096u);
  EXPECT_EQ(contextLength("prompt_ar128_cl512_3_of_4"), 512u);
  EXPECT_EQ(contextLength("vision_encoder"), 0u);
  EXPECT_EQ(contextLength("odd_cl_name"), 0u);
}

TEST(GraphSelection, ZeroKeepsEverything) {
  EXPECT_TRUE(graphsToKeep(tenGraphPart(), 0).empty());
}

TEST(GraphSelection, KeepsVariantsUpToTheOneThatCoversTheLength) {
  const auto names = tenGraphPart();
  const auto keep  = graphsToKeep(names, 2048);
  ASSERT_EQ(keep.size(), names.size());
  EXPECT_EQ(kept(names, keep),
            (std::vector<std::string>{"prompt_ar128_cl512_1_of_4", "prompt_ar128_cl1024_1_of_4",
                                      "prompt_ar128_cl2048_1_of_4", "token_ar1_cl512_1_of_4",
                                      "token_ar1_cl1024_1_of_4", "token_ar1_cl2048_1_of_4"}));
}

TEST(GraphSelection, LengthBetweenVariantsRoundsUp) {
  const auto names = tenGraphPart();
  const auto keep  = graphsToKeep(names, 2500);
  ASSERT_FALSE(keep.empty());
  EXPECT_EQ(kept(names, keep).size(), 8u);  // up to cl3072 for both AR widths
}

TEST(GraphSelection, LengthAboveEveryVariantKeepsEverything) {
  EXPECT_TRUE(graphsToKeep(tenGraphPart(), 8192).empty());
}

TEST(GraphSelection, LargestVariantKeepsEverything) {
  EXPECT_TRUE(graphsToKeep(tenGraphPart(), 4096).empty());
}

TEST(GraphSelection, GraphsWithoutContextLengthAreKept) {
  auto names = tenGraphPart();
  names.push_back("embedding_lut");
  const auto keep = graphsToKeep(names, 512);
  ASSERT_FALSE(keep.empty());
  EXPECT_TRUE(keep.back());
  EXPECT_EQ(kept(names, keep).size(), 3u);  // cl512 for both AR widths + the LUT
}
