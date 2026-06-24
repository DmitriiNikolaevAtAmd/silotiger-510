#!/usr/bin/env bash
set -e

echo "Installing pyrsmi for AMD GPU memory monitoring..."
pip install -q pyrsmi

# Sanity check
python3 -c "
from pyrsmi import rocml
rocml.smi_initialize()
n = rocml.smi_get_device_count()
print(f'pyrsmi: detected {n} GPU(s)')
for i in range(n):
    used = rocml.smi_get_device_memory_used(i)
    total = rocml.smi_get_device_memory_total(i)
    print(f'  GPU {i}: {used / 1e9:.2f} / {total / 1e9:.2f} GB used')
rocml.smi_shutdown()
"

echo "pyrsmi installed and verified."
