# SPDX-License-Identifier: Apache-2.0
"""Run the SGLang launch checks on both sides of the provider binding move."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch


@contextmanager
def admission(host, target):
    if hasattr(host, "ForwardBinding"):
        from sgl_nvidia_mega.binding import BINDING

        with patch.object(BINDING, "get_device_target", return_value=target):
            yield BINDING.resolve
    else:
        with (
            patch.object(host, "plugin_reasons", return_value=[]),
            patch.object(
                host, "current_platform", SimpleNamespace(is_cuda=lambda: True)
            ),
            patch.object(host, "get_device_target", return_value=target),
        ):
            yield host.handle_nvidia_megakernel
