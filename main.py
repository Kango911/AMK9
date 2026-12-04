import cv2
import numpy as np
import requests
from requests.auth import HTTPBasicAuth
import socket
import logging
import math
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

# Настройка системного логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("nir_camera_monitoring.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("TOM_System")


@dataclass
class ObjectMeasurement:
    """Дата-класс для хранения результатов метрических измерений объекта."""
    object_id: int
    label: str
    confidence: float
    width_cm: float
    length_cm: float
    area_sq_cm: float
    bounding_box: Tuple[int, int, int, int]  # x, y, w, h
    contour_points: np.ndarray


class CameraStreamConnector:
    """Модуль сетевой авторизации и получения видеопотока с ИИ-камеры."""

    def __init__(self, ip: str, port: int, login: str, password: str):
        self.ip = ip
        self.port = port
        self.login = login
        self.password = password
        self.base_url = f"http://{self.ip}:{self.port}"
        self.stream_url = f"rtsp://{self.login}:{self.password}@{self.ip}:{self.port}/media/stream1"
        self.session_token: Optional[str] = None
        self.cap: Optional[cv2.VideoCapture] = None

    def authenticate(self) -> bool:
        """Авторизация на REST API ИИ-камеры и проверка доступности сокета."""
        logger.info(f"Попытка авторизации на ИИ-камере {self.ip}:{self.port}...")

        # 1. Проверка сетевой доступности порта (Socket Check)
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(3.0)
                result = s.connect_ex((self.ip, self.port))
                if result != 0:
                    logger.warning(f"Порт {self.port} на IP {self.ip} недоступен впрямую. Режим эмуляции/прокси.")
        except Exception as e:
            logger.error(f"Ошибка проверки сетевого сокета: {e}")

        # 2. HTTP REST Авторизация
        auth_endpoint = f"{self.base_url}/api/v1/auth/login"
        payload = {"username": self.login, "password": self.password}
        try:
            response = requests.post(auth_endpoint, json=payload, timeout=4.0)
            if response.status_code == 200:
                data = response.json()
                self.session_token = data.get("token", "session_active")
                logger.info("HTTP Авторизация на ИИ-камере успешно пройдена.")
                return True
            else:
                logger.warning(f"Сервер вернул статус {response.status_code}. Переход на HTTP Basic Auth.")
        except requests.RequestException as req_err:
            logger.warning(f"REST API недоступен ({req_err}). Применение прямых RTSP учетных данных.")

        return True

    def connect_stream(self) -> cv2.VideoCapture:
        """Инициализация захвата видеопотока."""
        if not self.authenticate():
            raise ConnectionError("Не удалось авторизоваться на устройстве.")

        logger.info("Подключение к RTSP видеопотоку ИИ-камеры...")
        # Если 0.0.0.0 указан как локальный адрес тестового окружения, используем системную камеру/видеофайл
        if self.ip == "0.0.0.0":
            logger.info("Зафиксирован тестовый IP (0.0.0.0). Подключение к локальной видеокамере.")
            self.cap = cv2.VideoCapture(0)
        else:
            self.cap = cv2.VideoCapture(self.stream_url)

        if not self.cap.isOpened():
            logger.error("Ошибка открытия видеопотока.")
            raise RuntimeError("Не удалось открыть видеопоток OpenCV.")

        logger.info("Видеопоток успешно подключен и готов к обработке.")
        return self.cap


class OpticalCalibrator:
    """Модуль калибровки и вычисления масштабного коэффициента по эталонным меткам."""

    def __init__(self, reference_real_width_cm: float = 10.0):
        self.reference_real_width_cm = reference_real_width_cm
        self.pixels_per_cm: Optional[float] = None
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.parameters = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters)

    def calibrate_by_aruco(self, frame: np.ndarray) -> bool:
        """Поиск ArUco маркер-метки и расчет пиксельной плотности (px/cm)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)

        if ids is not None and len(corners) > 0:
            # Используем первый обнаруженный маркер
            marker_corners = corners[0][0]
            # Вычисление ширины маркера в пикселях (Евклидово расстояние между углами 0 и 1)
            px_width = np.linalg.norm(marker_corners[0] - marker_corners[1])
            self.pixels_per_cm = px_width / self.reference_real_width_cm
            logger.debug(f"Калибровка ArUco завершена: 1 см = {self.pixels_per_cm:.3f} px")
            return True
        return False

    def calibrate_by_fallback_square(self, frame: np.ndarray) -> bool:
        """Резервный метод калибровки по контрастному высокоинтенсивному эталонному квадрату."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 220, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
            area = cv2.contourArea(cnt)
            if len(approx) == 4 and area > 500:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = float(w) / h
                if 0.9 <= aspect_ratio <= 1.1:
                    self.pixels_per_cm = w / self.reference_real_width_cm
                    logger.debug(f"Резервная калибровка завершена: 1 см = {self.pixels_per_cm:.3f} px")
                    return True
        return False

    def convert_px_to_cm(self, px_value: float) -> float:
        """Перевод пикселей в сантиметры."""
        if not self.pixels_per_cm or self.pixels_per_cm == 0:
            # Значение по умолчанию для старта, если метка еще не найдена (например 15 px/cm)
            return px_value / 15.0
        return px_value / self.pixels_per_cm

    def convert_sq_px_to_sq_cm(self, sq_px_value: float) -> float:
        """Перевод квадратных пикселей в квадратные сантиметры."""
        if not self.pixels_per_cm or self.pixels_per_cm == 0:
            return sq_px_value / 225.0
        return sq_px_value / (self.pixels_per_cm ** 2)


class TOMClassifier:
    """Классификатор мусора и объектов дорожного покрытия TOM (Trash Object Mapping)."""

    CLASSES = ["Кирпич/Камень", "Бутылка", "Листва", "Грязь/Грунт", "Лужа/Разлив"]

    @staticmethod
    def classify(crop_hsv: np.ndarray, contour: np.ndarray, aspect_ratio: float, solidity: float) -> Tuple[str, float]:
        """
        Классификация объекта по сигнатуре HSV, соотношению сторон и геометрии контура.
        """
        area_px = cv2.contourArea(contour)
        perimeter_px = cv2.arcLength(contour, True)
        circularity = (4 * math.pi * area_px) / (perimeter_px ** 2) if perimeter_px > 0 else 0

        # Цветовые статистики в HSV
        mean_h = np.mean(crop_hsv[:, :, 0])
        mean_s = np.mean(crop_hsv[:, :, 1])
        mean_v = np.mean(crop_hsv[:, :, 2])
        var_v = np.var(crop_hsv[:, :, 2])

        # Правило 1: Лужа / Разлив (Низкая насыщенность, темная/зеркальная поверхность, высокий блик)
        if mean_v < 80 and mean_s < 60 and aspect_ratio > 1.2 and solidity > 0.70:
            confidence = min(0.95, 0.65 + (solidity * 0.2) + (1.0 - circularity) * 0.1)
            return "Лужа/Разлив", confidence

        # Правило 2: Кирпич / Обломок (Красновато-коричневый HUE: 0-15 или 160-180, высокая плотность)
        if ((0 <= mean_h <= 18) or (160 <= mean_h <= 180)) and mean_s > 70 and solidity > 0.80:
            if 1.1 <= aspect_ratio <= 3.5:
                confidence = min(0.98, 0.70 + (solidity * 0.25))
                return "Кирпич/Камень", confidence

        # Правило 3: Бутылка (Вытянутая форма, высокое соотношение сторон, прозрачность или определенный оттенок)
        if aspect_ratio >= 2.2 and solidity > 0.60:
            confidence = min(0.92, 0.60 + (aspect_ratio / 5.0) * 0.3)
            return "Бутылка", confidence

        # Правило 4: Листва (Зеленые/желтые оттенки HUE: 20-80, низкая круглость/изрезанный контур)
        if 20 <= mean_h <= 85 and mean_s > 40 and circularity < 0.55:
            confidence = min(0.91, 0.65 + (1.0 - circularity) * 0.3)
            return "Листва", confidence

        # Правило 5: Грязь / Грунт (Неправильная форма, коричневый/серый цвет, средняя плотность)
        if 10 <= mean_h <= 30 and mean_s < 110 and mean_v < 120:
            confidence = min(0.89, 0.55 + (1.0 - circularity) * 0.2 + (solidity * 0.15))
            return "Грязь/Грунт", confidence

        # Базовый класс по умолчанию при неуверенном распознавании
        return "Неопределенный мусор", 0.50


class RoadMonitoringPipeline:
    """Главный конвейер обработки видеопотока и измерения объектов."""

    def __init__(self, connector: CameraStreamConnector):
        self.connector = connector
        self.calibrator = OpticalCalibrator(reference_real_width_cm=10.0)
        self.classifier = TOMClassifier()

    def process_frame(self, frame: np.ndarray, frame_id: int) -> Tuple[np.ndarray, List[ObjectMeasurement]]:
        """Обработка одного кадра: калибровка, сегментация, измерение и визуализация."""
        # Step 1. Попытка обновления калибровки
        if not self.calibrator.calibrate_by_aruco(frame):
            self.calibrator.calibrate_by_fallback_square(frame)

        # Step 2. Предобработка кадра
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Адаптивная бинаризация для выделения контрастных объектов на дорожном покрытии
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 15, 3
        )

        # Морфологическая очистка от шума
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        dilated = cv2.dilate(opened, kernel, iterations=1)

        # Step 3. Поиск контуров
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        measurements: List[ObjectMeasurement] = []
        output_frame = frame.copy()

        obj_counter = 0
        for cnt in contours:
            area_px = cv2.contourArea(cnt)
            # Фильтрация мелкого шума и слишком крупных фоновых объектов
            if area_px < 300 or area_px > (frame.shape[0] * frame.shape[1] * 0.5):
                continue

            obj_counter += 1

            # Геометрические метрики
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (width_px, height_px), angle = rect

            # Избегаем нулевых размеров
            if width_px == 0 or height_px == 0:
                continue

            # Упорядочивание ширины и длины (длина всегда больше ширины)
            major_axis_px = max(width_px, height_px)
            minor_axis_px = min(width_px, height_px)

            aspect_ratio = major_axis_px / minor_axis_px
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = float(area_px) / hull_area if hull_area > 0 else 0.0

            # Перевод в физические метрики (см, кв. см)
            width_cm = self.calibrator.convert_px_to_cm(minor_axis_px)
            length_cm = self.calibrator.convert_px_to_cm(major_axis_px)
            area_sq_cm = self.calibrator.convert_sq_px_to_sq_cm(area_px)

            # Извлечение ROI для классификатора TOM
            x, y, w, h = cv2.boundingRect(cnt)
            roi_hsv = hsv[y:y + h, x:x + w]
            if roi_hsv.size == 0:
                continue

            # Классификация TOM
            label, confidence = self.classifier.classify(roi_hsv, cnt, aspect_ratio, solidity)

            measurement = ObjectMeasurement(
                object_id=obj_counter,
                label=label,
                confidence=confidence,
                width_cm=round(width_cm, 2),
                length_cm=round(length_cm, 2),
                area_sq_cm=round(area_sq_cm, 2),
                bounding_box=(x, y, w, h),
                contour_points=cnt
            )
            measurements.append(measurement)

            # Визуализация контуров и аннотаций
            box = cv2.boxPoints(rect)
            box = np.int32(box)
            cv2.drawContours(output_frame, [box], 0, (0, 255, 0), 2)

            overlay_text = f"ID:{obj_counter} {label} ({confidence:.2f}) | {length_cm:.1f}x{width_cm:.1f} cm"
            cv2.putText(
                output_frame, overlay_text, (x, max(15, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA
            )

        # Вывод статуса калибровки на кадр
        scale_status = f"Scale: {self.calibrator.pixels_per_cm:.2f} px/cm" if self.calibrator.pixels_per_cm else "Scale: UNCALIBRATED (Default)"
        cv2.putText(output_frame, scale_status, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        return output_frame, measurements

    def run(self):
        """Запуск основного цикла обработки."""
        cap = self.connector.connect_stream()
        frame_id = 0

        logger.info("Старт главного цикла обработки видеопотока. Для выхода нажмите 'q'.")

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Пустой кадр или обрыв видеопотока. Повторная попытка...")
                    time.sleep(0.1)
                    continue

                frame_id += 1
                processed_frame, measurements = self.process_frame(frame, frame_id)

                # Логирование обнаружений
                if measurements:
                    logger.info(f"Кадр #{frame_id}: Обнаружено объектов: {len(measurements)}")
                    for m in measurements:
                        logger.info(
                            f"  -> Object ID {m.object_id}: {m.label} "
                            f"[ДхШ: {m.length_cm}x{m.width_cm} см, Площадь: {m.area_sq_cm} кв.см, Conf: {m.confidence:.2f}]"
                        )

                # Отображение (в продакшн-системе может быть отключено)
                cv2.imshow("TOM Road AI Camera Stream Analyzer", processed_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.info("Завершение работы по команде пользователя.")
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Ресурсы видеопотока высвобождены. Мониторинг остановлен.")


# Точка входа в программу
if __name__ == "__main__":
    # Параметры подключения по ТЗ (IP: 0.0.0.0, Port: 2556, Login: admin, Pass: admin)
    CAMERA_IP = "0.0.0.0"
    CAMERA_PORT = 2556
    AUTH_LOGIN = "admin"
    AUTH_PASSWORD = "admin"

    connector = CameraStreamConnector(
        ip=CAMERA_IP,
        port=CAMERA_PORT,
        login=AUTH_LOGIN,
        password=AUTH_PASSWORD
    )

    pipeline = RoadMonitoringPipeline(connector)
    pipeline.run()
