.. Copyright (c) 2016, Johan Mabille, Sylvain Corlay 

   Distributed under the terms of the BSD 3-Clause License.

   The full license is in the file LICENSE, distributed with this software.

.. _arch-manipulation:
Architecture Manipulation
=========================

xsimd provides an high level description of the instruction sets it manipulates.
The mentioned types are primarily used as template parameters for :ref:`batch
<xsimd-batch-ref>`, and when interacting with :cpp:func:`xsimd::dispatch()`.

The best available architecture is available at compile time through
``xsimd::best_arch`` which is what ``xsimd::default_arch`` defaults to unless otherwise
configured.

.. doxygengroup:: architectures
   :project: xsimd
   :members:


.. _emulated-mode:
Emulated Mode
-------------

When compiled with the macro ``XSIMD_WITH_EMULATED`` set to ``1``, xsimd also
exhibits a specific architecture ``xsimd::emulated<N>``, which consists of a
vector of ``N`` bits emulated using scalar mode.
It is mostly available for testing and debugging.

The same macro enables ``xsimd::std_simd<N>``, which runs most arithmetic,
comparisons, bitwise operations and ``select`` on the vectors of ``<simd>`` (C++26) or
``<experimental/simd>``, and every other kernel as ``emulated<N>``. It has no
``long double``. ``std_simd<128>`` is the default architecture if the target has
no other one.

``std_simd<N>`` is ``emulated<N>`` itself if the standard library has no such
vectors, and with AVX-512 if the compiler is Clang or if AVX512BW or AVX512VL is
off. Compile all files of a program with the same AVX-512 options, because the
two types have different masks.
