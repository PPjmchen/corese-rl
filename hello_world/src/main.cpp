#include <M5Unified.h>

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  M5.Display.setTextSize(2);
  M5.Display.println("Hello CoreS3");
}

void loop() {
  M5.update();
  Serial.println("Hello CoreS3");
  delay(1000);
}
