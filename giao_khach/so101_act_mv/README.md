# SO-101 pick-and-place policy with the stock gripper (simulation)

This package runs a trained ACT policy that picks a 25 mm block (square or round) with an SO-101 arm and places it
in the blue target cell. The simulation uses the stock SO-101 gripper (one fixed jaw and one moving jaw).

Part of the training demonstrations change light, table color, block color, top camera pose and camera noise from one
episode to the next, so the policy tolerates some change of the scene.

## Contents

| Path | Purpose |
|---|---|
| `model/` | Trained policy (ACT, about 52 million parameters) |
| `robot/` | SO-101 MuJoCo model and meshes (see `robot/LICENSE`) |
| `chay_thu_lai.py` | Runs the policy in simulation and prints the success rate |
| `gap_khoi.py` | Scene and scripted helpers |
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
python chay_thu_lai.py --model model --ngau-nhien 1001 --do 2 --lan 1 --giay 30 --xem
```

Measure the success rate on 10 seeds without a window:

```
python chay_thu_lai.py --model model --ngau-nhien 1001 --do 10 --lan 1 --giay 30
```

Add `--canh-ngau-nhien` to give every seed its own light, table color, block color, top camera pose and camera noise:

```
python chay_thu_lai.py --model model --ngau-nhien 1001 --do 10 --lan 1 --giay 30 --canh-ngau-nhien
```

Each run prints `seed N: OK` or `seed N: FAIL`, then one summary line (`dat X/Y`: runs that placed the block).

## Results

All numbers come from simulation, with a 30 s limit and one grasp attempt per seed. A run counts as a success when
the block rests in the target cell less than 15 mm from its center.

Table 1 gives the success rate on 400 seeds that were used neither for training nor for choosing the model.

**Table 1: success rate in the default scene**

| **Seeds** | **Square block** | **Round block** | **Total** |
|---|---|---|---|
| 7001-7100 | 50/50 | 40/50 | 90/100 |
| 50001-50200 | 97/100 | 76/100 | 173/200 |
| 80001-80100 | 49/50 | 42/50 | 91/100 |
| All 400 seeds | 196/200 | 158/200 | **354/400 (88.5%)** |

The standard error of the 400-seed result is about 1.6 points. Most failures are round blocks that land just outside
the 15 mm limit, mostly 16 to 21 mm from the target center.

Table 2 shows how the success rate changes when the simulation differs from the conditions of the training data.
Each row uses the 50 seeds 1001-1050.

**Table 2: success rate under changed conditions**

| **Condition** | **Result** |
|---|---|
| Default scene | 45/50 |
| Light, colors, top camera pose and camera noise all randomized (`--canh-ngau-nhien`) | 37/50 |
| Bright light (x1.6) | 40/50 |
| Top camera shifted by 3 cm | 38/50 |
| Top camera turned by 5 degrees | 37/50 |
| Strong camera noise | 39/50 |
| Half the friction of the block | 30/50 |
| Block twice as heavy | 48/50 |
| Command delay of 3 control steps | 44/50 |
| Every arm joint command offset by 1 degree | 26/50 |
| Every arm joint command offset by 3 degrees | 2/50 |

The standard error of a 50-seed result is about 4 to 6 points.

## Notes

- **Calibrate the joints.** A constant offset of 1 degree between the commanded and the real joint angles drops the
  success rate to 26/50, and 3 degrees drops it to 2/50. The policy cannot detect such an offset from the camera images
  and the joint readings.
- The round block is harder than the square block for the stock gripper, mainly because of placement precision.
- The result applies to this simulation model only. It does not predict the success rate of a real arm.
- The policy runs on the CPU.
- Results differ by 1 to 2 points between machines because the policy inference is not bit-exact.
- Comments in `gap_khoi.py` are in Vietnamese.
