# XIAO hand tracker - tonight's run sheet

Board: **XIAO nRF52840 Sense** (has the LSM6DS3 6-axis IMU). The XIAO ESP32S3 Sense has a camera + mic but **no IMU**, so this needs the nRF52840 one.

## 1. Flash the XIAO (Arduino IDE, ~5 min)
1. File > Preferences > Additional Boards Manager URLs: `https://files.seeedstudio.com/arduino/package_seeeduino_boards_index.json`
2. Boards Manager: install **Seeed nRF52 mbed-enabled Boards**, select **Seeed XIAO BLE Sense - nRF52840**.
3. Library Manager: install **Seeed Arduino LSM6DS3**.
4. Open `imu_stream/imu_stream.ino`, upload. Serial Monitor should show lines like `D,512,5120345,12,-8,1004,35,-22,41`.
5. **Close the Serial Monitor** (the Python script needs the port).

If upload hangs: double-tap the tiny reset button to enter bootloader, re-select the port, upload again.

## 2. Python (VS Code terminal)
```
pip install pyserial numpy scipy matplotlib
python hand_tracker.py ports          # should auto-detect the XIAO
```
If auto-detect fails, put the port before the command: `python hand_tracker.py --port COM5 live`

## 3. Collect data (~10 min)
| step | command | what to do |
|---|---|---|
| USB latency | `python hand_tracker.py latency` | nothing - 200 pings |
| drift | `python hand_tracker.py record -o still.csv -s 120` | leave the XIAO flat on the table, don't touch the table |
| target signal | `python hand_tracker.py record -o motion.csv -s 30` | hold XIAO, arm resting at side 5 s -> raise / point / rotate wrist / wave ~20 s -> back to rest 5 s |
| analysis | `python hand_tracker.py analyze --still still.csv --motion motion.csv` | makes `results/fig1-4*.png` + `results/results.md` |
| live sim | `python hand_tracker.py live --log demo.csv` | hold still at side 2 s (origin), then move. Close window -> latency saved |

Run `analyze` again after `live` and the latency table in `results.md` fills in with your live number.

## 4. Live sim controls
- **space**: re-center (hold still at your side ~1.5 s) - this is the "origin point" like a VR controller recenter
- **t**: toggle position (orientation-only is rock solid; position is experimental and drifts)
- "time since re-center" counter on screen: note when the box visibly drifts -> that's your "how long until drift is noticeable" number

## 5. Latency ground truth (optional but strong for the slides)
Film your hand + the screen with a phone in 240 fps slow-mo. Snap your wrist; count frames between the hand moving and the box moving. frames / 240 x 1000 = ms.

## What the plots are
- `fig1_raw_signal.png` - raw accel + gyro and fused roll/pitch/yaw (the low-frequency signal graph)
- `fig2_fft_psd.png` - FFT + PSD, with where 95%/99% of the energy sits
- `fig3_stft.png` - STFT spectrogram (1.28 s window, 0.32 s hop)
- `fig4_drift.png` - orientation and position drift on the still recording
