"""GPU installation and runtime diagnostics for TIGER."""

import argparse
import json
import platform
import sys
from importlib.util import find_spec

from graph_tiger.utils import (
    gpu_status,
    networkx_gpu_status,
    system_gpu_status
)


def _installation(system, platform_name, machine, python):
    """Choose one extra compatible with the driver and all detected devices."""
    machine = machine.lower()
    if platform_name not in ('Windows', 'Linux') or machine not in ('amd64', 'x86_64', 'aarch64', 'arm64'):
        return None, 'GPU packages require a supported 64-bit Windows or Linux system.'
    if not (3, 10) <= python <= (3, 14):
        return None, 'Use Python 3.10 through 3.14 for GPU support.'

    version = system['cuda_version']
    capabilities = [device['compute_capability'] for device in system['devices']]
    if not version or not capabilities or None in capabilities:
        return None, 'Could not determine CUDA compatibility. Check nvidia-smi and the GPU guide.'
    cuda = tuple(map(int, version.split('.')))
    capability = min(capabilities)
    # CUDA 13 dropped support for architectures older than Turing.
    major = 13 if cuda >= (13, 0) and capability >= 7.5 else 12
    cugraph = platform_name == 'Linux' and python >= (3, 11)
    if capability < 5 or (cugraph and capability < 7):
        return None, 'The GPU does not meet the hardware requirements for this extra. See the GPU guide.'
    if cuda < ((12, 2) if cugraph else (12, 0)):
        return None, 'Update the NVIDIA driver and run tiger-gpu-status again.'
    if platform_name == 'Windows' and machine in ('arm64', 'aarch64') and major == 12:
        return None, 'On Windows ARM64, GPU support requires CUDA 13.'

    command = f'pip install "graph-tiger[gpu-cu{major}]"'
    if cugraph:
        command += ' --extra-index-url https://pypi.nvidia.com'
    return command, 'Run this command, then check again with tiger-gpu-status.'


def gpu_report():
    """Return NVIDIA hardware, CuPy, and nx-cugraph readiness information.

    :return: device and backend status records. The system record includes an install_command
        when a compatible GPU extra is needed, or None otherwise.
    """

    system = system_gpu_status()
    cupy = gpu_status()
    system['install_command'] = None
    if cupy['available']:
        system['guidance'] = 'GPU acceleration is ready.'
    elif not system['available']:
        system['guidance'] = 'Use TIGER on the CPU or check your NVIDIA driver.'
    elif find_spec('cupy') is not None:
        system['guidance'] = 'CuPy is installed but could not run. Check the GPU guide before reinstalling.'
    else:
        system['install_command'], system['guidance'] = _installation(
            system, platform.system(), platform.machine(), sys.version_info[:2]
        )
    return {'system': system, 'cupy': cupy, 'networkx': networkx_gpu_status()}


def main(args=None):
    """Print a GPU readiness report and return zero when CuPy can execute.

    :param args: command-line arguments. None reads the process arguments.
    :return: exit code 0 if CuPy works, otherwise 1
    """

    parser = argparse.ArgumentParser(
        description='Check NVIDIA, CuPy, and nx-cugraph readiness for TIGER.'
    )
    parser.add_argument('--json', action='store_true', dest='as_json')
    options = parser.parse_args(args)
    report = gpu_report()

    if options.as_json:
        print(json.dumps(report, indent=2))
    else:
        system = report['system']
        for device in system['devices']:
            print('{name} (driver {driver_version}, {memory_mib} MiB)'.format(**device))
        if system.get('cuda_version'):
            print('Driver supports CUDA {}.'.format(system['cuda_version']))
        if report['cupy']['available']:
            if platform.system() == 'Linux':
                print('Optional NetworkX backend: {}'.format(report['networkx']['reason']))
        elif not system['available']:
            print(system['reason'])
        elif not system['install_command']:
            print(report['cupy']['reason'])
        print(system['guidance'])
        if system['install_command']:
            print(system['install_command'])

    return 0 if report['cupy']['available'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
