// XIAO MG24 Sense -> streams raw LSM6DS3TR-C accel+gyro over USB serial.
// Improvements over lab06: configurable ODR / ranges from Python, burst-reads all 6 axes in one
// I2C transaction, emits a sample whenever the sensor's output changed (not a millis() timer, and not the
// STATUS flags, which are unreliable when an I2C read takes about as long as a sample period), microsecond
// timestamps and a sequence counter so the host can detect dropped samples.
//
// Host -> device commands (newline terminated):
//   PING                       -> READY
//   CFG <odr_hz> <accel_g> <gyro_dps>
//                              -> OK,CFG,<odr>,<accel_g>,<gyro_dps>,<g_per_lsb>,<dps_per_lsb>
//                                 odr: 13 26 52 104 208 416 833 1660 3330 6660
//                                 accel_g: 2 4 8 16        gyro_dps: 125 245 500 1000 2000
//   START                      -> OK,START   then lines:  D,seq,t_us,ax,ay,az,gx,gy,gz   (raw int16)
//   STOP                       -> OK,STOP
#include <LSM6DS3.h>
#include <Wire.h>

// The Seeed LSM6DS3 library does `#define Wire Wire1` for the XIAO MG24 (inside the library only): the IMU is on
// Wire1. Anything we configure on the bus (clock speed) must therefore target Wire1, not Wire.
#if defined(ARDUINO_XIAO_MG24)
#define IMU_WIRE Wire1
#else
#define IMU_WIRE Wire
#endif

LSM6DS3 imu(I2C_MODE, 0x6A);

// Must match `--baud` in record.py. 115200 is what lab06 used and is known to work. A data line is ~45 bytes, so
// 115200 carries ~230 samples/s -> use --rate 104 or lower. For 208+ Hz raise both (try 460800) and verify the
// recorder reports no lost samples.
const uint32_t BAUD = 460800;

int rateHz = 416, accelG = 4, gyroDps = 500;
bool streaming = false;
bool haveLast = false;  // true once `last` (previous raw sample) holds data; cleared on START
uint32_t seq = 0;
char cmdBuf[48];
uint8_t cmdLen = 0;

// Minimal integer -> text (no printf dependency). Writes `sv` (signed) if nonzero path used, else `uv` (unsigned).
char* putInt(char* p, int32_t sv, uint32_t uv) {
  uint32_t u;
  if (sv != 0) {
    if (sv < 0) { *p++ = '-'; u = (uint32_t)(-(int64_t)sv); } else { u = (uint32_t)sv; }
  } else {
    u = uv;
  }
  char tmp[11];
  int n = 0;
  do { tmp[n++] = '0' + (u % 10); u /= 10; } while (u);
  while (n) *p++ = tmp[--n];
  return p;
}

float gyroDpsPerLsb() {
  switch (gyroDps) {
    case 125:  return 0.004375f;
    case 245:  return 0.00875f;
    case 500:  return 0.0175f;
    case 1000: return 0.035f;
    default:   return 0.070f;
  }
}

bool validOdr(int r) {
  return r == 13 || r == 26 || r == 52 || r == 104 || r == 208 || r == 416 || r == 833 || r == 1660 || r == 3330 || r == 6660;
}

bool applyConfig() {
  imu.settings.gyroEnabled = 1;
  imu.settings.gyroRange = gyroDps;
  imu.settings.gyroSampleRate = rateHz;
  imu.settings.gyroBandWidth = 400;
  imu.settings.gyroFifoEnabled = 0;
  imu.settings.accelEnabled = 1;
  imu.settings.accelRange = accelG;
  imu.settings.accelSampleRate = rateHz;
  // accel anti-alias filter: keep it above the band we care about but below Nyquist
  imu.settings.accelBandWidth = rateHz >= 833 ? 400 : rateHz >= 416 ? 200 : rateHz >= 208 ? 100 : 50;
  imu.settings.accelFifoEnabled = 0;
  imu.settings.tempEnabled = 0;
  bool ok = imu.begin() == 0;
  IMU_WIRE.setClock(400000);  // imu.begin() (re)initialises the bus at the slow default (100 kHz); the LSM6DS3 does 400 kHz
  uint8_t c3 = 0;             // CTRL3_C: set BDU (bit 6, a 16-bit output is never half-updated while read) and keep IF_INC (bit 2)
  imu.readRegister(&c3, 0x12);
  imu.writeRegister(0x12, c3 | 0x44);
  return ok;
}

// Reconfigure on the fly by writing the sensor's control registers directly (no second imu.begin()).
// CTRL1_XL (0x10): ODR[7:4] | FS_XL[3:2] | BW_XL[1:0]     CTRL2_G (0x11): ODR[7:4] | FS_G[3:2] | FS_125[1]
bool applyRegisters() {
  uint8_t odr;
  switch (rateHz) {
    case 13: odr = 0x1; break;   case 26: odr = 0x2; break;   case 52: odr = 0x3; break;
    case 104: odr = 0x4; break;  case 208: odr = 0x5; break;  case 416: odr = 0x6; break;
    case 833: odr = 0x7; break;  case 1660: odr = 0x8; break; case 3330: odr = 0x9; break;
    default: odr = 0xA; break;   // 6660
  }
  uint8_t fsXl = accelG == 2 ? 0x0 : accelG == 16 ? 0x1 : accelG == 4 ? 0x2 : 0x3;
  uint8_t fsG = gyroDps == 125 ? 0x02 : gyroDps == 245 ? 0x00 : gyroDps == 500 ? 0x04 : gyroDps == 1000 ? 0x08 : 0x0C;
  uint8_t xl = (odr << 4) | (fsXl << 2);
  uint8_t gy = (odr << 4) | fsG;
  imu.writeRegister(0x10, xl);
  imu.writeRegister(0x11, gy);
  uint8_t rx = 0, rg = 0;
  imu.readRegister(&rx, 0x10);
  imu.readRegister(&rg, 0x11);
  return rx == xl && rg == gy;
}

// Timing diagnostics, run with the BENCH command (blocks for ~1.5 s). Reports on the board's own clock:
//   sensor_hz:   how many distinct new samples the sensor delivers per second while we only poll I2C (should equal the ODR)
//   xl_hz/g_hz:  how often the accel / gyro ready flags were seen (informational; undercounts when I2C is slow)
//   i2c_us:      time for one 16-byte status+data read
//   serial_us:   time to send one typical data line
//   ctrl1/ctrl2: CTRL1_XL / CTRL2_G register values (high nibble = ODR code, 6 = 416 Hz)
void bench() {
  streaming = false;
  uint8_t b[16], prev[12];
  bool have = false;
  uint32_t polls = 0, nBoth = 0, nXl = 0, nG = 0;
  uint32_t t0 = micros();
  while (micros() - t0 < 1000000UL) {
    imu.readRegisterRegion(b, 0x1E, 16);   // status + temp + gyro + accel (same data the stream reads, plus 4 bytes)
    polls++;
    if (b[0] & 1) nXl++;                   // flag counts: only shown for information, they undercount on a slow bus
    if (b[0] & 2) nG++;
    if (!have || memcmp(b + 4, prev, 12) != 0) {   // a genuinely new sample, as the stream loop decides it
      nBoth++;
      memcpy(prev, b + 4, 12);
      have = true;
    }
  }
  uint32_t elapsed = micros() - t0;
  static const char line[] = "X,12345,1234567890,-1234,-1234,-1234,-1234,-1234,-1234\n";
  uint32_t t1 = micros();
  for (int i = 0; i < 100; i++) Serial.write((const uint8_t*)line, sizeof(line) - 1);
  uint32_t serialUs = (micros() - t1) / 100;
  uint8_t c1 = 0, c2 = 0;
  imu.readRegister(&c1, 0x10);
  imu.readRegister(&c2, 0x11);
  Serial.print("BENCH,sensor_hz="); Serial.print(nBoth);
  Serial.print(",xl_hz="); Serial.print(nXl);
  Serial.print(",g_hz="); Serial.print(nG);
  Serial.print(",i2c_us="); Serial.print(elapsed / (polls ? polls : 1));
  Serial.print(",serial_us="); Serial.print(serialUs);
  Serial.print(",line_bytes="); Serial.print((int)sizeof(line) - 1);
  Serial.print(",ctrl1="); Serial.print(c1);
  Serial.print(",ctrl2="); Serial.println(c2);
}

void handleCommand(char* cmd) {
  if (!strcmp(cmd, "BENCH")) {
    bench();
  } else if (!strcmp(cmd, "PING")) {
    Serial.println("READY");
  } else if (!strcmp(cmd, "START")) {
    seq = 0;
    haveLast = false;
    streaming = true;
    Serial.println("OK,START");
  } else if (!strcmp(cmd, "STOP")) {
    streaming = false;
    Serial.println("OK,STOP");
  } else if (!strncmp(cmd, "CFG", 3)) {
    // parse three integers with strtol (sscanf is unreliable on this core)
    long v[3];
    char* p = cmd + 3;
    for (int i = 0; i < 3; i++) {
      char* e;
      v[i] = strtol(p, &e, 10);
      if (e == p) {
        Serial.println("ERR,CFG,parse");
        return;
      }
      p = e;
    }
    int r = (int)v[0], a = (int)v[1], g = (int)v[2];
    bool okA = (a == 2 || a == 4 || a == 8 || a == 16);
    bool okG = (g == 125 || g == 245 || g == 500 || g == 1000 || g == 2000);
    if (!validOdr(r) || !okA || !okG) {
      Serial.print("ERR,CFG,value,got r=");
      Serial.print(r); Serial.print(" a="); Serial.print(a); Serial.print(" g="); Serial.print(g);
      Serial.print(" raw=["); Serial.print(cmd); Serial.println("]");
      return;
    }
    streaming = false;
    rateHz = r; accelG = a; gyroDps = g;
    if (!applyRegisters()) {
      Serial.println("ERR,CFG,readback");
      return;
    }
    Serial.print("OK,CFG,");
    Serial.print(rateHz); Serial.print(',');
    Serial.print(accelG); Serial.print(',');
    Serial.print(gyroDps); Serial.print(',');
    Serial.print(accelG / 32768.0f, 8); Serial.print(',');
    Serial.println(gyroDpsPerLsb(), 8);
  } else {
    Serial.println("ERR,UNKNOWN");
  }
}

void pollSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (cmdLen) {
        cmdBuf[cmdLen] = 0;
        handleCommand(cmdBuf);
        cmdLen = 0;
      }
    } else if (cmdLen < sizeof(cmdBuf) - 1) {
      cmdBuf[cmdLen++] = c;
    }
  }
}

void setup() {
  Serial.begin(BAUD);
  while (!Serial);

  pinMode(PD5, OUTPUT);       // IMU power enable on the XIAO MG24 Sense (same as lab06)
  digitalWrite(PD5, HIGH);
  delay(100);

  if (!applyConfig()) {
    Serial.println("ERROR");
    while (1);
  }
  Serial.println("READY");
}

void loop() {
  pollSerial();
  if (!streaming) return;

  // ONE I2C transaction per poll: OUTX_L_G (0x22) .. OUTZ_H_XL (0x2D) = 12 bytes: gyro X,Y,Z then accel X,Y,Z (low,high).
  // A new sample is recognised by its bytes differing from the previous read (six noisy 16-bit values never repeat
  // exactly). The STATUS flags are not used: if the read takes a good part of a sample period, a sample can arrive
  // between reading the status and reading the data, and the flag would be missed for a sample we already consumed.
  uint32_t t = micros();
  static uint8_t last[12];
  uint8_t b[12];
  imu.readRegisterRegion(b, 0x22, 12);
  if (haveLast && memcmp(b, last, 12) == 0) return;   // sensor has not produced a new sample yet
  memcpy(last, b, 12);
  haveLast = true;
  int16_t gx = (int16_t)(b[1] << 8 | b[0]);
  int16_t gy = (int16_t)(b[3] << 8 | b[2]);
  int16_t gz = (int16_t)(b[5] << 8 | b[4]);
  int16_t ax = (int16_t)(b[7] << 8 | b[6]);
  int16_t ay = (int16_t)(b[9] << 8 | b[8]);
  int16_t az = (int16_t)(b[11] << 8 | b[10]);

  char line[96];
  char* p = line;
  *p++ = 'D';
  *p++ = ','; p = putInt(p, (int32_t)0, seq++);
  *p++ = ','; p = putInt(p, (int32_t)0, t);
  const int16_t vals[6] = {ax, ay, az, gx, gy, gz};
  for (int i = 0; i < 6; i++) {
    *p++ = ',';
    p = putInt(p, vals[i], 0);
  }
  *p++ = '\n';
  Serial.write((uint8_t*)line, p - line);
}
