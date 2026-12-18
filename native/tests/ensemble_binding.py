"""Run inside an MPI launcher, including recovery after asymmetric failures."""

import numpy as np

import wavesleuth_mpi as mpi


def fails(call):
    try:
        call()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("All ranks must reject the batch")


def sample(index):
    return index, np.random.default_rng([35, index]).normal()


if __name__ == "__main__":
    assert mpi.broadcast(mpi.rank == 0)
    fails(lambda: mpi.broadcast([] if mpi.rank == 0 else False))
    fails(lambda: mpi.agree(np.ones(2) if mpi.rank == 1 else True))
    fails(lambda: mpi.agree(mpi.rank != 1))
    fails(lambda: mpi.run(3, 2, sample, first=mpi.rank))
    fails(lambda: mpi.run(-1 if mpi.rank == 1 else 2, 2, sample))
    fails(lambda: mpi.run(4, 1, lambda i: [1./(i-2)]))
    fails(lambda: mpi.run(4, 1, lambda i: [i, i] if i == 1 else [i]))
    fails(lambda: mpi.run(4, 1, lambda i: [np.inf if i == 1 else i]))
    for n in (0, 1, 5, 19):
        for policy in ("block", "cyclic"):
            data = mpi.run(n, 2, sample, schedule=policy, first=500)
            if mpi.rank == 0:
                ref = np.array([sample(i+500) for i in range(n)]).reshape(n, 2)
                np.testing.assert_array_equal(data, ref)
            else:
                assert data is None
    mpi.barrier()
