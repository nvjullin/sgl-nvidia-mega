# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GB300 kernels of attention TP inside DP attention: the push collectives (``sp_push``) and the GEMMs that
push their rows into them."""
