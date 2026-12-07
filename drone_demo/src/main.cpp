// 2D drone flown by an RLtools neural-network policy.
//   - Touch the screen: the drone flies to your finger.
//   - Tilt the board: gravity follows the real world (IMU) and the drone compensates.
#include <M5Unified.h>
#include "policy.h"

static M5Canvas canvas(&M5.Display);

// Physics constants: keep identical to train/drone_env.py
const float G = 9.81f, DT = 0.05f, ANG_ACC = 30.0f, ANG_DRAG = 2.0f, DRAG = 0.5f;
const uint32_t FRAME_MS = 50;        // one physics step per frame, so the simulation runs in real time
const float PX_PER_M = 80.0f;        // the 320 x 240 screen shows a 4 m x 3 m world
const float X_WALL = 1.9f, Y_WALL = 1.4f;

// Drone state in screen coordinates (metres, x right, y up, angle counter-clockwise)
float x = 0, y = -1, vx = 0, vy = 0, th = 0, w = 0;
float target_x = 0, target_y = 0;
float phi = 0;                       // direction of real "up" on the screen, clockwise from screen-up
float action[ACTION_DIM] = {0, 0};   // rotor commands in [-1, 1] (left, right)
uint32_t infer_us = 0, step_count = 0, last_touch_ms = 0;
float self_test_diff = 0;

const int TRAIL = 24;
int16_t trail_x[TRAIL], trail_y[TRAIL];

static float wrap_pi(float a) {
  while (a > PI) a -= TWO_PI;
  while (a < -PI) a += TWO_PI;
  return a;
}
static int px(float metres_x) { return 160 + (int)(PX_PER_M * metres_x); }
static int py(float metres_y) { return 120 - (int)(PX_PER_M * metres_y); }

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  canvas.setColorDepth(8);
  canvas.createSprite(320, 240);
  for (int i = 0; i < TRAIL; i++) { trail_x[i] = px(x); trail_y[i] = py(y); }

  self_test_diff = policy_self_test();  // should be about 0: same output as on the training server
  M5.Display.setTextSize(2);
  M5.Display.setCursor(10, 100);
  M5.Display.printf("self-test diff %.1e", self_test_diff);
  delay(1500);
}

void loop() {
  uint32_t frame_start = millis();
  M5.update();

  // 1. Where is "up"? Use the accelerometer unless the board lies flat.
  float ax, ay, az;
  if (M5.Imu.getAccel(&ax, &ay, &az)) {
    float measured = (sqrtf(ax * ax + ay * ay) > 0.35f) ? atan2f(ax, ay) : 0.0f;
    phi = wrap_pi(phi + 0.35f * wrap_pi(measured - phi));
  }
  float sin_phi = sinf(phi), cos_phi = cosf(phi);

  // 2. Target: the last touched point, or a random point after 8 s without touch.
  if (M5.Touch.getCount() > 0) {
    auto t = M5.Touch.getDetail();
    target_x = constrain((t.x - 160) / PX_PER_M, -1.8f, 1.8f);
    target_y = constrain((120 - t.y) / PX_PER_M, -1.3f, 1.3f);
    last_touch_ms = millis();
  } else if (millis() - last_touch_ms > 8000 && step_count % 80 == 0) {
    target_x = random(-160, 161) / 100.0f;
    target_y = random(-110, 111) / 100.0f;
  }

  // 3. Observation, expressed relative to real gravity (this is what the policy was trained on)
  float dx = target_x - x, dy = target_y - y;
  float observation[OBSERVATION_DIM] = {
    (dx * cos_phi - dy * sin_phi) / 2, (dx * sin_phi + dy * cos_phi) / 2,
    (vx * cos_phi - vy * sin_phi) / 3, (vx * sin_phi + vy * cos_phi) / 3,
    sinf(th + phi), cosf(th + phi), w / 5};

  // 4. Neural network: observation -> rotor commands
  uint32_t t0 = micros();
  policy_act(observation, action);
  infer_us = micros() - t0;

  // 5. Drone physics (same equations as train/drone_env.py, with gravity along the real "down")
  float u_left = (constrain(action[0], -1.0f, 1.0f) + 1) / 2;
  float u_right = (constrain(action[1], -1.0f, 1.0f) + 1) / 2;
  float thrust = G * (u_left + u_right);
  vx += (-thrust * sinf(th) - G * sin_phi - DRAG * vx) * DT;
  vy += (thrust * cosf(th) - G * cos_phi - DRAG * vy) * DT;
  w += (ANG_ACC * (u_right - u_left) - ANG_DRAG * w) * DT;
  x += vx * DT;
  y += vy * DT;
  th = wrap_pi(th + w * DT);
  if (fabsf(x) > X_WALL) { x = constrain(x, -X_WALL, X_WALL); vx = 0; }  // walls
  if (fabsf(y) > Y_WALL) { y = constrain(y, -Y_WALL, Y_WALL); vy = 0; }
  step_count++;

  // 6. Draw
  canvas.fillSprite(TFT_BLACK);
  trail_x[step_count % TRAIL] = px(x);
  trail_y[step_count % TRAIL] = py(y);
  for (int i = 0; i < TRAIL; i++) canvas.drawPixel(trail_x[i], trail_y[i], TFT_DARKGREY);

  int tpx = px(target_x), tpy = py(target_y);                // target
  canvas.drawCircle(tpx, tpy, 9, TFT_RED);
  canvas.drawLine(tpx - 13, tpy, tpx + 13, tpy, TFT_RED);
  canvas.drawLine(tpx, tpy - 13, tpx, tpy + 13, TFT_RED);

  canvas.drawCircle(296, 24, 14, TFT_DARKGREY);              // compass: green line points to real "up"
  canvas.drawLine(296, 24, 296 + (int)(13 * sin_phi), 24 - (int)(13 * cos_phi), TFT_GREEN);

  float bx = cosf(th), by = sinf(th);                        // drone body axis
  int cx = px(x), cy = py(y);
  int lx = cx - (int)(18 * bx), ly = cy + (int)(18 * by);    // left rotor
  int rx = cx + (int)(18 * bx), ry = cy - (int)(18 * by);    // right rotor
  int fl = 3 + (int)(18 * u_left), fr = 3 + (int)(18 * u_right);  // flame lengths
  canvas.drawWideLine(lx, ly, lx + (int)(fl * by), ly + (int)(fl * bx), 2, TFT_ORANGE);
  canvas.drawWideLine(rx, ry, rx + (int)(fr * by), ry + (int)(fr * bx), 2, TFT_ORANGE);
  canvas.drawWideLine(lx, ly, rx, ry, 2, TFT_WHITE);
  canvas.fillCircle(lx, ly, 4, TFT_CYAN);
  canvas.fillCircle(rx, ry, 4, TFT_CYAN);
  canvas.fillCircle(cx, cy, 5, TFT_WHITE);

  canvas.setTextSize(1);
  canvas.setTextColor(TFT_WHITE);
  canvas.setCursor(4, 4);
  canvas.printf("RLtools policy: %u us", (unsigned)infer_us);
  canvas.setCursor(4, 228);
  canvas.print("touch: set target    tilt: change gravity");
  canvas.pushSprite(0, 0);

  // 7. Status line once per second, then keep a steady frame rate
  if (step_count % 20 == 0) {
    Serial.printf("dist=%.2f angle=%.0fdeg rotors=%.2f,%.2f up=%.0fdeg infer=%uus frame=%ums selftest=%g\n",
                  sqrtf(dx * dx + dy * dy), th * 57.3f, u_left, u_right, phi * 57.3f,
                  (unsigned)infer_us, (unsigned)(millis() - frame_start), self_test_diff);
  }
  uint32_t elapsed = millis() - frame_start;
  if (elapsed < FRAME_MS) delay(FRAME_MS - elapsed);
}
