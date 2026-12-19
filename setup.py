import os
from setuptools import setup

this_dir = os.path.dirname(os.path.abspath(__file__))

setup(
    name='flash_kda',
    version='0.0.1+mars3.10.2.6torch2.13',
    description='FlashKDA: Flash Kimi Delta Attention (Mars X201 / HTHPCC port, Triton fused-recurrent)',
    license='MIT',
    packages=['flash_kda', 'flash_kda._vendor'],
    python_requires='>=3.10',
    zip_safe=False,
)