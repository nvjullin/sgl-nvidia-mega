# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
"""ERNIE 5.5 low-latency kernels for SM100/SM103."""

# Cap co-resident push blocks so concurrent late-partial and gate streams keep SMs.
MAX_PUSH_BLOCKS = 128
