# Projet IRGPUA

Klervi Choblet, Médéric Lavirotte, Zahra Ben Akremi

## Programmes

- `main` : version CPU fournie
- `main_gpu` : version GPU à la main
- `main_indus` : version GPU avec CUB et Thrust

## Compiler

Il faut CUDA 12, CMake 3.26.4 et OpenMP.

```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j
```

## Lancer

Mettre les images dans `images/`. Puis, depuis `build` :

```bash
./main
./main_gpu
./main_indus
```

Les images réparées sont écrites dans `build`.

## Tester

```bash
./test_compact
./test_equalize
./test_reduce
./bench_reduce
```

## Slides et captures

- Slides : `slides/presentation.pptx`
- Captures Nsight : `screenshots/` et `profiling/`
