import argparse
from collections import deque
from pathlib import Path

import cv2
import pandas as pd


DEFAULT_MOTION_THRESHOLD = 0.02
DEFAULT_BUFFER_SIZE = 5
OUTPUT_VIDEO_NAME = 'output.mp4'
OUTPUT_EVENTS_NAME = 'events.csv'
OUTPUT_REPORT_NAME = 'report.txt'
STATE_LABELS = {
    'empty': 'свободен',
    'occupied': 'занят',
}


def detect_motion(frame, background_subtractor, roi, motion_threshold):
    # Определяем движение внутри выбранной области стола через вычитание фона.
    x, y, w, h = roi
    roi_frame = frame[y:y + h, x:x + w]

    # Если ROI некорректный или пустой, движение не считаем.
    if roi_frame.size == 0 or w <= 0 or h <= 0:
        return False, 0.0

    # Строим маску переднего плана и оставляем только явные пиксели движения.
    foreground_mask = background_subtractor.apply(roi_frame)
    _, binary_mask = cv2.threshold(foreground_mask, 200, 255, cv2.THRESH_BINARY)

    motion_pixels = cv2.countNonZero(binary_mask)
    roi_area = float(w * h)
    motion_ratio = motion_pixels / roi_area

    return motion_ratio >= motion_threshold, motion_ratio


def analytics(events_df):
    # Считаем задержки между каждым событием empty и следующим approach.
    delays = []
    last_empty_timestamp = None

    # После empty ждём ближайший approach и считаем разницу во времени.
    for row in events_df.itertuples(index=False):
        if row.event == 'empty':
            last_empty_timestamp = row.timestamp
        elif row.event == 'approach' and last_empty_timestamp is not None:
            delays.append(row.timestamp - last_empty_timestamp)
            last_empty_timestamp = None

    if delays:
        average_delay = sum(delays) / len(delays)
        print(f'Средняя задержка: {average_delay:.2f} сек')
        return average_delay

    print('Среднюю задержку посчитать не удалось: нет пар empty -> approach.')
    return None


def write_report(video_path, roi, events_df, average_delay, report_path):
    # Делаем короткий текстовый отчёт для бизнеса или тестового.
    approach_count = int((events_df['event'] == 'approach').sum()) if not events_df.empty else 0
    occupied_count = int((events_df['event'] == 'occupied').sum()) if not events_df.empty else 0
    empty_count = int((events_df['event'] == 'empty').sum()) if not events_df.empty else 0

    lines = [
        'Отчёт по видеоаналитике столика',
        '',
        f'Видео: {video_path.name}',
        f'ROI: x={roi[0]}, y={roi[1]}, w={roi[2]}, h={roi[3]}',
        f'Количество подходов к столу: {approach_count}',
        f'Количество переходов в состояние occupied: {occupied_count}',
        f'Количество переходов в состояние empty: {empty_count}',
    ]

    if average_delay is None:
        lines.append('Средняя задержка между empty и следующим approach: не удалось посчитать')
    else:
        lines.append(f'Средняя задержка между empty и следующим approach: {average_delay:.2f} сек')

    report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_roi(roi_values):
    # Позволяем либо передать ROI через аргументы, либо выбрать его вручную.
    if roi_values is None:
        return None

    x, y, w, h = roi_values
    if w <= 0 or h <= 0:
        return None

    return int(x), int(y), int(w), int(h)


def process_video(video_path, motion_threshold, buffer_size, roi_values=None):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f'Не удалось открыть видео: {video_path}')
        return None

    # Если FPS не удалось прочитать, используем безопасное значение по умолчанию.
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ok, first_frame = capture.read()
    if not ok or first_frame is None:
        print('Не удалось прочитать первый кадр видео.')
        capture.release()
        return None

    # В интерактивном режиме пользователь выбирает стол мышкой на первом кадре.
    parsed_roi = parse_roi(roi_values)
    if parsed_roi is None:
        roi = cv2.selectROI('Выберите столик', first_frame, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow('Выберите столик')
        x, y, w, h = [int(value) for value in roi]
    else:
        x, y, w, h = parsed_roi

    if w == 0 or h == 0:
        print('ROI не выбран. Обработка остановлена.')
        capture.release()
        return None

    output_video_path = Path.cwd() / OUTPUT_VIDEO_NAME
    events_csv_path = Path.cwd() / OUTPUT_EVENTS_NAME
    report_path = Path.cwd() / OUTPUT_REPORT_NAME

    writer = cv2.VideoWriter(
        str(output_video_path),
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        print(f'Не удалось создать выходное видео: {output_video_path}')
        capture.release()
        return None

    background_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=16,
        detectShadows=True,
    )

    # Один раз инициализируем модель фона на выбранной области, чтобы снизить шум в начале.
    background_subtractor.apply(first_frame[y:y + h, x:x + w])

    # Буфер хранит последние решения о наличии движения и сглаживает мигание состояния.
    motion_buffer = deque([False] * buffer_size, maxlen=buffer_size)
    current_state = 'empty'
    events = []

    def log_event(timestamp, event_name):
        # Сохраняем события в удобном для DataFrame виде.
        events.append({'timestamp': round(timestamp, 4), 'event': event_name})

    frame_index = 0
    frame = first_frame

    while frame is not None:
        motion_detected, _ = detect_motion(frame, background_subtractor, (x, y, w, h), motion_threshold)
        motion_buffer.append(motion_detected)

        # Решение по состоянию принимаем не по одному кадру, а по большинству в буфере.
        positive_votes = sum(motion_buffer)
        smoothed_motion = positive_votes > (len(motion_buffer) / 2.0)
        next_state = 'occupied' if smoothed_motion else 'empty'

        timestamp = frame_index / fps
        if next_state != current_state:
            # approach — это отдельное событие только для перехода empty -> occupied.
            if current_state == 'empty' and next_state == 'occupied':
                log_event(timestamp, 'approach')
            log_event(timestamp, next_state)
            current_state = next_state

        # Цвет рамки показывает текущее состояние стола на выходном видео.
        color = (0, 255, 0) if current_state == 'empty' else (0, 0, 255)
        display_state = STATE_LABELS[current_state]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            f'Состояние: {display_state}',
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)

        ok, next_frame = capture.read()
        if not ok or next_frame is None:
            break

        frame = next_frame
        frame_index += 1

    capture.release()
    writer.release()
    cv2.destroyAllWindows()

    # Журнал событий сохраняем даже если он пустой, чтобы результат был воспроизводимым.
    events_df = pd.DataFrame(events, columns=['timestamp', 'event'])
    events_df.to_csv(events_csv_path, index=False)

    print(f'Размеченное видео сохранено в: {output_video_path}')
    print(f'Журнал событий сохранён в: {events_csv_path}')

    if events_df.empty:
        print('События не обнаружены.')

    average_delay = analytics(events_df)
    write_report(video_path, (x, y, w, h), events_df, average_delay, report_path)
    print(f'Текстовый отчёт сохранён в: {report_path}')

    return {
        'roi': (x, y, w, h),
        'average_delay': average_delay,
        'output_video_path': output_video_path,
        'events_csv_path': events_csv_path,
        'report_path': report_path,
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Прототип детекции занятости столика по видео.')
    parser.add_argument('--video', required=True, help='Путь к входному видеофайлу.')
    parser.add_argument(
        '--motion-threshold',
        type=float,
        default=DEFAULT_MOTION_THRESHOLD,
        help='Порог доли движения внутри ROI.',
    )
    parser.add_argument(
        '--buffer-size',
        type=int,
        default=DEFAULT_BUFFER_SIZE,
        help='Размер буфера для сглаживания решений majority vote.',
    )
    parser.add_argument(
        '--roi',
        type=int,
        nargs=4,
        metavar=('X', 'Y', 'W', 'H'),
        help='Необязательный фиксированный ROI, чтобы пропустить интерактивный выбор.',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    video_path = Path(args.video)

    if not video_path.exists():
        print(f'Видео не найдено: {video_path}')
        return

    if args.buffer_size <= 0:
        print('Размер буфера должен быть больше нуля.')
        return

    process_video(video_path, args.motion_threshold, args.buffer_size, args.roi)


if __name__ == '__main__':
    main()
