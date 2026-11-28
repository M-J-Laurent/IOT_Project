// imu_stream.ino — XIAO nRF52840 Sense IMU streamer for the hand-tracking project
//
// Board package : "Seeed nRF52 mbed-enabled Boards"  (Boards Manager)
//   Board        : "Seeed XIAO BLE Sense - nRF52840"
//   Boards Manager URL: https://files.seeedstudio.com/arduino/package_seeeduino_boards_index.json
// Library       : "Seeed Arduino LSM6DS3"  (Library Manager)
//
// Output (one line per sample, 100 Hz):
//   D,seq,t_us,ax_mg,ay_mg,az_mg,gx_cdps,gy_cdps,gz_cdps
//   accel in milli-g, gyro in centi-deg/s (integers -> one fast snprintf, no float printf needed)
// Host commands:
//   'p'  -> replies "#PONG,<micros>" immediately (used to measure USB latency)
//
// IMPORTANT: close the Arduino Serial Monitor before running the Python script (only one program can own the port).

#include <LSM6DS3.h>
#include <Wire.h>
#include <math.h>

const uint32_t FS_HZ     = 100;                 // sampling rate (hand motion is < ~15 Hz)
const uint32_t PERIOD_US = 1000000UL / FS_HZ;   // 10 ms

LSM6DS3 imu(I2C_MODE, 0x6A);   // built-in IMU on the Sense
uint32_t nextTick;
uint32_t seq = 0;
char buf[96];

static long q(float x, float k) { return lroundf(x * k); }

void setup() {
  Serial.begin(115200);
  while (!Serial) { delay(10); }   // wait for USB host

  imu.settings.accelRange      = 4;     // ±4 g   (hand motion rarely exceeds 3 g)
  imu.settings.accelSampleRate = 104;   // sensor ODR just above our 100 Hz read rate
  imu.settings.accelBandWidth  = 50;    // anti-alias filter below Nyquist (50 Hz)
  imu.settings.gyroRange       = 500;   // ±500 dps (fast wrist flicks ~300-400 dps)
  imu.settings.gyroSampleRate  = 104;

  if (imu.begin() != 0) {
    while (1) { Serial.println("#ERR IMU init failed (check board = XIAO BLE *Sense*)"); delay(1000); }
  }
  Serial.println("#OK D,seq,t_us,ax_mg,ay_mg,az_mg,gx_cdps,gy_cdps,gz_cdps");
  nextTick = micros();
}

void loop() {
  // 1) answer latency pings right away
  while (Serial.available()) {
    if (Serial.read() == 'p') {
      int n = snprintf(buf, sizeof(buf), "#PONG,%lu\n", (unsigned long)micros());
      Serial.write(buf, n);
    }
  }

  // 2) fixed-rate sampling (by sample, every 10 ms)
  uint32_t now = micros();
  if ((int32_t)(now - nextTick) < 0) return;
  nextTick += PERIOD_US;
  if ((int32_t)(now - nextTick) > (int32_t)(5 * PERIOD_US)) nextTick = now + PERIOD_US;  // resync if we fell behind

  float ax = imu.readFloatAccelX(), ay = imu.readFloatAccelY(), az = imu.readFloatAccelZ();  // g
  float gx = imu.readFloatGyroX(),  gy = imu.readFloatGyroY(),  gz = imu.readFloatGyroZ();   // deg/s

  int n = snprintf(buf, sizeof(buf), "D,%lu,%lu,%ld,%ld,%ld,%ld,%ld,%ld\n",
                   (unsigned long)seq++, (unsigned long)now,
                   q(ax, 1000), q(ay, 1000), q(az, 1000),
                   q(gx, 100),  q(gy, 100),  q(gz, 100));
  Serial.write(buf, n);
}
