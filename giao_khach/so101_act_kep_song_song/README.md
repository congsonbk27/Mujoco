# SO-101 pick-and-place policy with a parallel gripper (simulation)

This package runs a trained ACT policy that picks a 25 mm block (square or round) with an SO-101 arm and places it
in the blue target cell. The simulation uses a **parallel gripper model** (two sliding fingers) instead of the
stock hinged jaw. The gripper is a simplified simulation model, not a printable design.

## Contents

| Path | Purpose |
|---|---|
| `model/` | Trained policy (ACT, 100000 training steps, about 52 million parameters) |
| `robot/` | SO-101 MuJoCo model and meshes (see `robot/LICENSE`) |
| `chay_thu_lai.py` | Runs the policy in simulation and prints the success rate |
| `gap_khoi.py`, `kep_song_song.py` | Scene, scripted helpers and the parallel gripper model |

## Install

1. Install Python 3.12.
2. Create a virtual environment and install the packages:

   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Run

Run from this folder. The block position and shape come from the seed: odd seeds give a square block, even seeds a
round block.

Open a window and watch two runs (close the window to start the next seed):

```
python chay_thu_lai.py --kep parallel --model model --ngau-nhien 1001 --do 2 --lan 1 --giay 30 --xem
```

Measure the success rate on 10 seeds without a window:

```
python chay_thu_lai.py --kep parallel --model model --ngau-nhien 1001 --do 10 --lan 1 --giay 30
```

Each run prints `seed N: OK` or `seed N: FAIL`, then one summary line (`dat X/Y`: runs that placed the block).

## Notes

- The policy runs on the CPU. Expect a few minutes per seed without a GPU.
- Results differ by 1 to 2 points between machines because the policy inference is not bit-exact.
- Measured in simulation on 300 seeds not used for training: about 92% of the runs place the block in the target
  cell within 30 s. The result applies to this simulation model only and does not predict the success rate of a
  printed gripper.
- Comments in `gap_khoi.py` are in Vietnamese.
