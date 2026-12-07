# RL policy on the M5Stack CoreS3 (ESP32-S3)

Train a neural-network policy on a server, export it with [RLtools](https://github.com/rl-tools/rl-tools), and run it on an M5Stack CoreS3.

The demo is a 2D drone flown by the policy: touch the screen and the drone flies to your finger; tilt the board and gravity follows the real world.

Tested with Windows 11 (PC) and Ubuntu 22.04 (server).

---

## Part 1: Set up the PC and flash Hello World

### 1.1 Install the tools

Git is assumed to be installed. In PowerShell:

```powershell
winget install --id Python.Python.3.12 -e --source winget --scope user
```

Close PowerShell, open a new one, then:

```powershell
python -m pip install platformio intelhex
```

PlatformIO builds the code and uploads it to the board.

### 1.2 Get the code

```powershell
git clone https://github.com/ppjmchen/corese-rl.git cores3-rl
```

```powershell
cd cores3-rl
```

All PC commands below are run from this folder.

### 1.3 Connect the board

Plug the CoreS3 into the PC with a USB-C data cable. No driver is needed. Check that it is detected:

```powershell
pio device list
```

It appears as `USB Serial Device (COMx)` with `VID:PID=303A:1001`.

### 1.4 Flash Hello World

```powershell
pio run -d hello_world -t upload
```

The first build downloads the ESP32 toolchain and takes about 6 minutes. The screen then shows `Hello CoreS3`.

### 1.5 Read the serial output

```powershell
pio device monitor -d hello_world
```

It prints `Hello CoreS3` every second. Press Ctrl+C to quit.

---

## Part 2: Train a policy on the server and run it on the board

The repository already contains a trained policy (`drone_demo/src/checkpoint.h`). To only try the demo, skip to 2.3.

### 2.1 Set up the server

Log in to the Ubuntu server over SSH. It needs `git` and `g++` (`sudo apt install git build-essential` if missing).

Install `uv` (Python environment manager, no sudo needed):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new shell, then get the code and install the Python packages:

```bash
git clone https://github.com/ppjmchen/corese-rl.git cores3-rl
```

```bash
cd cores3-rl/train
```

```bash
uv venv
```

```bash
uv pip install -r requirements.txt
```

### 2.2 Train and export the policy

```bash
.venv/bin/python train.py checkpoint.h
```

Training takes about 5 minutes on the CPU (no GPU needed). The mean return rises to about 230. The test flight at the end should finish within a few centimetres of the target. The trained network is written to `checkpoint.h`.

### 2.3 Copy the policy to the PC

On the PC, in the `cores3-rl` folder (replace `<user>` and `<server>`):

```powershell
scp <user>@<server>:cores3-rl/train/checkpoint.h drone_demo/src/checkpoint.h
```

### 2.4 Flash the demo

```powershell
pio run -d drone_demo -t upload
```

- **Touch** the screen: the red target moves there and the drone flies to it.
- **Tilt** the board while holding it upright: the green compass line shows real "up", and the drone leans against the new gravity.
- Leave it alone for 8 seconds and the target starts moving by itself.

Check the serial output:

```powershell
pio device monitor -d drone_demo
```

`selftest` should be about `1e-07` (the board computes the same output as the server) and `infer` about `900us` per policy step.

---

## How it works

| File | What it does |
| --- | --- |
| `train/drone_env.py` | The drone simulation as a Gymnasium environment |
| `train/train.py` | Trains with RLtools SAC, then exports the weights as C++ code (`checkpoint.h`) |
| `drone_demo/src/checkpoint.h` | The trained network: 7 inputs, two hidden layers of 64, 4 outputs |
| `drone_demo/src/policy.cpp` | Runs the network on the board with RLtools |
| `drone_demo/src/main.cpp` | Same drone simulation in C++, plus touch, IMU and drawing |
| `drone_demo/lib/RLtools` | RLtools headers, copied from the `rltools` 2.2.1 Python package |

To deploy your own policy: change the environment in `drone_env.py`, mirror the same physics and observation in `main.cpp`, retrain, and flash.

## If something fails

- **Upload fails:** hold the reset button about 2 seconds until the green LED lights, release, and upload again.
- **Port busy / access denied:** close every serial monitor; only one program can use the COM port.
- **`pio` or `python` not found:** open a new PowerShell window.
- **Switch the board off:** unplug USB, then long-press the left power button.
