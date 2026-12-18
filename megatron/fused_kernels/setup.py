# Copyright (c) 2025, EleutherAI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
from pathlib import Path

srcpath = Path(__file__).parent.absolute()

nvcc_flags = [
    "-O3",
    "--use_fast_math",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
]
cuda_ext_args = {"cxx": ["-O3"], "nvcc": nvcc_flags}
layernorm_cuda_args = {
    "cxx": ["-O3"],
    "nvcc": nvcc_flags + ["-maxrregcount=50"],
}
setup(
    name="fused_kernels",
    version="0.0.2",
    author="EleutherAI",
    author_email="contact@eleuther.ai",
    include_package_data=False,
    ext_modules=[
        CUDAExtension(
            name="scaled_upper_triang_masked_softmax_cuda",
            sources=[
                str(srcpath / "scaled_upper_triang_masked_softmax.cpp"),
                str(srcpath / "scaled_upper_triang_masked_softmax_cuda.cu"),
            ],
            extra_compile_args=cuda_ext_args,
        ),
        CUDAExtension(
            name="scaled_masked_softmax_cuda",
            sources=[
                str(srcpath / "scaled_masked_softmax.cpp"),
                str(srcpath / "scaled_masked_softmax_cuda.cu"),
            ],
            extra_compile_args=cuda_ext_args,
        ),
        CUDAExtension(
            name="fused_rotary_positional_embedding",
            sources=[
                str(srcpath / "fused_rotary_positional_embedding.cpp"),
                str(srcpath / "fused_rotary_positional_embedding_cuda.cu"),
            ],
            extra_compile_args=cuda_ext_args,
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
