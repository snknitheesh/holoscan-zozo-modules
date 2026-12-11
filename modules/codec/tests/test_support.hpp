// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// A minimal check-and-count harness: the SDK image has no unit-test framework,
// and these tests need none beyond named checks and a failing exit status.

#pragma once

#include <unistd.h>

#include <cstdio>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace holoscan::codec::test {

inline int& failures() {
  static int count = 0;
  return count;
}

inline void check(bool condition, const std::string& what, const char* file, int line) {
  if (!condition) {
    ++failures();
    std::cerr << file << ':' << line << ": check failed: " << what << '\n';
  }
}

struct TestCase {
  std::string name;
  std::function<void()> body;
};

// The exit status CTest reads as "skipped" (SKIP_RETURN_CODE).
inline constexpr int kSkipped = 77;

// Runs every case, reporting each, and returns the process exit status.
inline int run(const std::vector<TestCase>& cases) {
  for (const TestCase& test : cases) {
    const int before = failures();
    try {
      test.body();
    } catch (const std::exception& error) {
      ++failures();
      std::cerr << test.name << ": unexpected exception: " << error.what() << '\n';
    }
    std::cout << (failures() == before ? "[ PASS ] " : "[ FAIL ] ") << test.name << '\n';
  }
  std::cout << (failures() == 0 ? "all passed" : std::to_string(failures()) + " check(s) failed")
            << '\n';
  return failures() == 0 ? 0 : 1;
}

// What `body` writes to standard output and standard error (the SDK's log among it), which is
// also passed on to standard output once it returns.
inline std::string output_of(const std::function<void()>& body) {
  std::cout.flush();
  std::cerr.flush();
  std::fflush(nullptr);
  std::FILE* file = std::tmpfile();
  const int out = file != nullptr ? ::dup(1) : -1;
  const int err = file != nullptr ? ::dup(2) : -1;
  if (out < 0 || err < 0 || ::dup2(::fileno(file), 1) < 0 || ::dup2(::fileno(file), 2) < 0) {
    // Nothing to capture into: run it as it is.
    if (out >= 0) {
      ::dup2(out, 1);
      ::close(out);
    }
    if (err >= 0) {
      ::dup2(err, 2);
      ::close(err);
    }
    if (file != nullptr) std::fclose(file);
    body();
    return {};
  }
  // Restores the outputs and returns what was written, also writing it to standard output.
  const auto finish = [&] {
    std::cout.flush();
    std::cerr.flush();
    std::fflush(nullptr);
    ::dup2(out, 1);
    ::dup2(err, 2);
    ::close(out);
    ::close(err);
    std::string text;
    std::rewind(file);
    for (int c = std::fgetc(file); c != EOF; c = std::fgetc(file)) {
      text.push_back(static_cast<char>(c));
    }
    std::fclose(file);
    std::cout << text;
    return text;
  };
  try {
    body();
  } catch (...) {
    (void)finish();
    throw;
  }
  return finish();
}

template <typename Exception, typename Body>
bool throws(Body&& body) {
  try {
    std::forward<Body>(body)();
  } catch (const Exception&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

}  // namespace holoscan::codec::test

#define VERIFY(condition) \
  ::holoscan::codec::test::check((condition), #condition, __FILE__, __LINE__)
#define VERIFY_MSG(condition, message) \
  ::holoscan::codec::test::check((condition), (message), __FILE__, __LINE__)
