name = "mizchi/nn"

version = "0.1.3"

import {
  "moonbitlang/async@0.22.11",
  "mizchi/blas@0.1.3",
  "mizchi/numbt@0.2.4",
  "moonbitlang/x@0.5.9",
}

readme = "README.md"

repository = "https://github.com/mizchi/nn"

license = "Apache-2.0"

keywords = [ "neural-network", "tensor", "moonbit" ]

description = "Neural network training library for MoonBit"

source = "src"

warnings = "-1-6-9-67"

preferred_target = "native"

supported_targets = "native"

options(
  "--moonbit-unstable-prebuild": "src/scripts/native-link.py",
)
