# SO-101 pick-and-place policy with a parallel gripper, trained for changing conditions (simulation)

This package runs a trained ACT policy that picks a 25 mm block (square or round) with an SO-101 arm and places it
in the blue target cell. The simulation uses a **parallel gripper model** (two sliding fingers) instead of the
stock hinged jaw. The gripper is a simplified simulation model, not a printable design.

The policy was trained on demonstrations in which light, table color, block color, top camera pose and camera noise
change from one episode to the next. It tolerates these changes better than a policy trained in one fixed scene.

## Contents

| Path | Purpose |
|---|---|
| `model/` | Trained policy (ACT, 100000 training steps, about 52 million parameters) |
| `robot/` | SO-101 MuJoCo model and meshes (see `robot/LICENSE`) |
| `chay_thu_lai.py` | Runs the policy in simulation and prints the success rate |
| `gap_khoi.py`, `kep_song_song.py` | Scene, scripted helpers and the parallel gripper model |
| `ngau_nhien_hoa.py` | Randomization of light, colors and camera pose, used by `--canh-ngau-nhien` |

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

Add `--canh-ngau-nhien` to give every seed its own light, table color, block color, top camera pose and camera noise:

```
python chay_thu_lai.py --kep parallel --model model --ngau-nhien 1001 --do 10 --lan 1 --giay 30 --canh-ngau-nhien
```

Each run prints `seed N: OK` or `seed N: FAIL`, then one summary line (`dat X/Y`: runs that placed the block).

## Results

All numbers come from simulation, 30 s limit, one attempt per seed unless a row says otherwise, on seeds not used for training.

| Test | Result |
|---|---|
| 300 seeds not used for training (100 hold-out 89, 200 untouched 170), default scene | 259/300 (86%, standard error 2 points) |
| 50 seeds, every seed randomized (`--canh-ngau-nhien` conditions) | 44/50 |
| 50 seeds, default scene | 44/50 |
| 100 dev seeds, default scene, up to two grasp attempts (`--lan 2`) | 92/100 (89/100 with one attempt) |
| 50 seeds, bright light (x1.6) | 41/50 |
| 50 seeds, top camera turned by 5 degrees | 45/50 |
| 50 seeds, strong camera noise | 42/50 |
| 50 seeds, every arm joint command offset by 1 degree | 41/50 |
| 50 seeds, every arm joint command offset by 3 degrees | 9/50 |

The standard error of a 50-seed result is about 4 points.

## Notes

- **Calibrate the joints.** A constant offset of 3 degrees between the commanded and the real joint angles drops the
  success rate to 9/50. The policy cannot detect such an offset from the camera images and the joint readings.
- The result applies to this simulation model only. It does not predict the success rate of a printed gripper or of a
  real arm.
- The policy runs on the CPU. Expect a few minutes per seed without a GPU.
- Results differ by 1 to 2 points between machines because the policy inference is not bit-exact.
- Comments in `gap_khoi.py` are in Vietnamese.
