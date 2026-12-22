#!/usr/bin/env python3
"""Локальный S3-эмулятор (moto) для self-hosted Langfuse вместо MinIO.

Зачем: Langfuse v3 требует рабочий S3-эндпоинт для ingestion (event upload),
но образы MinIO могут быть недоступны в реестре Docker (зеркала/прокси).
Moto — чистый Python S3-эмулятор, ставится через pip и работает на хосте.

Запуск:
  .venv/bin/python s3-emulator.py            # порт по умолчанию 9100
  .venv/bin/python s3-emulator.py 9100       # явный порт

После запуска поднимай стек: docker compose --env-file compose.env up -d
"""

from __future__ import annotations

import signal
import sys
import time
import urllib.request

from moto.server import ThreadedMotoServer

DEFAULT_PORT = 9100
BUCKET = "langfuse"


def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PORT

    server = ThreadedMotoServer(ip_address="0.0.0.0", port=port)
    server.start()
    print("[s3-emulator] moto S3 запущен на порту {}".format(port))

    # Создаём бакет, который ждёт Langfuse.
    request = urllib.request.Request(
        "http://127.0.0.1:{}/{}".format(port, BUCKET), method="PUT"
    )
    try:
        urllib.request.urlopen(request, timeout=5)
        print("[s3-emulator] бакет '{}' готов".format(BUCKET))
    except Exception as exc:
        print("[s3-emulator] предупреждение: бакет не создан: {}".format(exc))

    print("[s3-emulator] Ctrl+C для остановки.")
    try:
        while True:
            time.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        server.stop()
        print("\n[s3-emulator] остановлен.")
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    sys.exit(main())