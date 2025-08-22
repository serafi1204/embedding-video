import json
import cv2
import numpy as np
from moviepy.editor import VideoFileClip, ColorClip, CompositeVideoClip, ImageClip
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import os
import io
import matplotlib.pyplot as plt

# --- 설정 (MODERN & SLEEK DESIGN) ---
VIDEO_PATH = "data.mp4"
JSON_PATH = "data.json"
PROFILE_JSON_PATH = "profile.json"
OUTPUT_PATH = "output_presentation_modern_flow_final.mp4"
PHOTO_PATH = "."  # 인식된 고양이 사진이 저장된 폴더 (예: 0.png, 1.png...)

CANVAS_WIDTH = 1920
CANVAS_HEIGHT = 1080
RIGHT_PANEL_WIDTH = 900
RIGHT_PANEL_X_START = CANVAS_WIDTH - RIGHT_PANEL_WIDTH
PADDING = 10  # 좌우 패딩을 더 좁게 수정
SPACING = 40 # 이미지와 그래프 간격 확장

# **고정된 레이아웃 크기**
THUMBNAIL_SIZE = 150
PHOTO_SIZE = 150
GRAPH_HEIGHT = 200
GRAPH_WIDTH = 350

TEXT_FONT_SIZE = 24
LABEL_FONT_SIZE = 20
FONT_PATH = "NanumGothicBold.ttf"

# 현대적인 색상 팔레트
BACKGROUND_COLOR = "#f0f2f5"
PANEL_COLOR = "#ffffff"
ACCENT_COLOR_1 = "#3498db"
ACCENT_COLOR_2 = "#2ecc71"
ACCENT_COLOR_3 = "#e74c3c"
TEXT_COLOR = "#2c3e50"
LINE_COLOR = "#bdc3c7"
BOUNDING_BOX_COLOR = (0, 0, 255) # 빨간색 BGR

CAT_COLORS_HEX = {
    0: ACCENT_COLOR_1,
    1: ACCENT_COLOR_2,
    2: ACCENT_COLOR_3
}

# 폰트 로드
try:
    text_font = ImageFont.truetype(FONT_PATH, TEXT_FONT_SIZE)
    label_font = ImageFont.truetype(FONT_PATH, LABEL_FONT_SIZE)
except IOError:
    print(f"경고: 폰트 파일 '{FONT_PATH}'를 찾을 수 없습니다. 기본 폰트를 사용합니다.")
    text_font = ImageFont.load_default()
    label_font = ImageFont.load_default()

# 전역 변수로 색상 정의
TEXT_COLOR_RGB = tuple(int(TEXT_COLOR[i:i+2], 16) for i in (1, 3, 5))

# --- 디자인 개선을 위한 추가 설정 ---
CORNER_RADIUS = 20


# --- 데이터 로드 ---
def load_json(path):
    """지정된 경로에서 JSON 파일을 로드합니다."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"오류: '{path}' 파일을 읽거나 파싱할 수 없습니다. {e}")
        return None

# 코사인 유사도 계산 함수
def cosine_similarity(v1, v2):
    """두 벡터의 코사인 유사도를 계산합니다."""
    v1 = np.array(v1)
    v2 = np.array(v2)
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0
    return dot_product / (norm_v1 * norm_v2)

# --- Matplotlib 그래프 생성 함수 ---
def create_line_graph_image(vectors, colors, labels, graph_size):
    """
    주어진 데이터로 선 그래프를 생성하고 PIL 이미지로 반환합니다.
    이때, 각 벡터를 정규화하고 평균 필터를 적용하여 부드럽게 만듭니다.
    """
    def normalize_vector(vec):
        """벡터를 0과 1 사이로 정규화하는 헬퍼 함수."""
        if not isinstance(vec, np.ndarray) or vec.size == 0:
            return []
        min_val = np.min(vec)
        max_val = np.max(vec)
        if max_val == min_val:
            return np.zeros_like(vec).tolist()
        return ((vec - min_val) / (max_val - min_val)).tolist()

    def avg_filter_vector(vec, window_size=20):
        """벡터에 평균 필터를 적용하여 부드럽게 만듭니다."""
        if not vec:
            return []
        padded_vec = np.pad(vec, (window_size // 2, window_size - window_size // 2 - 1), mode='edge')
        smoothed_vec = np.convolve(padded_vec, np.ones(window_size) / window_size, mode='valid')
        return smoothed_vec.tolist()

    try:
        plt.style.use('seaborn-v0_8-darkgrid')
        fig, ax = plt.subplots(figsize=(graph_size[0]/100, graph_size[1]/100), dpi=100)
        
        # 탐지된 벡터와 프로필 벡터를 명확하게 분리
        detected_vec = np.array(vectors[0])
        profile_vectors = [np.array(v) for v in vectors[1:]]

        # 각 벡터에 대해 정규화 및 평균 필터 처리
        processed_detected_vec = avg_filter_vector(normalize_vector(detected_vec))
        processed_profile_vectors = [avg_filter_vector(normalize_vector(vec)) for vec in profile_vectors]

        # 탐지된 벡터는 항상 강조
        ax.plot(processed_detected_vec, color=colors[0], label=labels[0], linewidth=2)
        
        # 나머지 프로필 벡터에 대해 코사인 유사도 기반 채도 조절
        max_label = 0
        for i, profile_vec in enumerate(profile_vectors):
            label = labels[i + 1]
            color = colors[i + 1]
            processed_vec = processed_profile_vectors[i]
            
            # 코사인 유사도 계산
            similarity = cosine_similarity(detected_vec, profile_vec)
            if (max_label < similarity):
                max_label = i


        for i, profile_vec in enumerate(profile_vectors):
            label = labels[i + 1]
            color = colors[i + 1]
            processed_vec = processed_profile_vectors[i]
            
            if (i != max_label):
                alpha = 0.2 # 최소 투명도 설정
            else: 
                alpha = 1.0
            
            rgb_color = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
            rgba_color = (rgb_color[0]/255, rgb_color[1]/255, rgb_color[2]/255, alpha)

            ax.plot(processed_vec, color=rgba_color, linewidth=2)
        
        ax.set_facecolor(PANEL_COLOR)
        ax.spines['bottom'].set_color(LINE_COLOR)
        ax.spines['left'].set_color(LINE_COLOR)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(colors=LINE_COLOR)
        ax.grid(color=LINE_COLOR, linestyle='--', linewidth=0.5, axis='y')
        
        ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor=LINE_COLOR)
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.1)
        buf.seek(0)
        graph_img = Image.open(buf).convert('RGBA')
        plt.close(fig)
        return graph_img
    except Exception as e:
        print(f"그래프 생성 오류: {e}")
        return None
    
# 둥근 모서리 패널을 생성하는 헬퍼 함수
def get_rounded_panel(width, height, radius, color):
    """둥근 모서리 패널을 생성하는 헬퍼 함수"""
    panel = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    mask = Image.new('L', (width, height), 255)
    draw_mask = ImageDraw.Draw(mask)
    draw_mask.rectangle((0, 0, width, height), fill=0)
    draw_mask.rounded_rectangle((0, 0, width, height), radius=radius, fill=255)
    
    draw_panel = ImageDraw.Draw(panel)
    draw_panel.rounded_rectangle((0, 0, width, height), radius=radius, fill=color)
    
    return panel, mask

# 그림자 관련 코드를 제거하고, 단순히 둥근 모서리만 적용하도록 변경
def draw_rounded_image(canvas_pil, image_pil, pos, corner_radius):
    """둥근 모서리만 적용하여 이미지를 그리는 헬퍼 함수"""
    rounded_mask = Image.new('L', image_pil.size, 0)
    draw_mask = ImageDraw.Draw(rounded_mask)
    draw_mask.rounded_rectangle((0, 0, image_pil.width, image_pil.height), radius=corner_radius, fill=255)
    
    canvas_pil.paste(image_pil, pos, rounded_mask)

# 화살표 그리는 헬퍼 함수
def draw_arrow(start, end, draw_obj, fill_color, width=3, head_size=15):
    draw_obj.line([start, end], fill=fill_color, width=width)
    
    # 화살촉 그리기
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    angle = np.arctan2(dy, dx)
    arrow_tip_points = [
        (end[0], end[1]),
        (end[0] - head_size * np.cos(angle - np.pi/6), end[1] - head_size * np.sin(angle - np.pi/6)),
        (end[0] - head_size * np.cos(angle + np.pi/6), end[1] - head_size * np.sin(angle + np.pi/6))
    ]
    draw_obj.polygon(arrow_tip_points, fill=fill_color, outline=fill_color)

# --- 메인 로직 ---
if __name__ == "__main__":
    all_data = load_json(JSON_PATH)
    profile_data = load_json(PROFILE_JSON_PATH)
    if not all_data or not profile_data:
        print("필수 데이터 파일이 누락되었습니다. 프로그램을 종료합니다.")
        exit()

    video_clip = VideoFileClip(VIDEO_PATH)
    
    print("클립 로드 완료.")

    # --- 레이아웃 계산 ---
    content_width = RIGHT_PANEL_WIDTH - (PADDING * 2)

    # 비디오 클립 준비
    video_resized = video_clip.resize(width=RIGHT_PANEL_X_START)
    video_y_offset = (CANVAS_HEIGHT - video_resized.h) / 2
    video_positioned = video_resized.set_position((0, video_y_offset))
    
    background_clip = ColorClip(size=(CANVAS_WIDTH, CANVAS_HEIGHT), color=tuple(int(BACKGROUND_COLOR[i:i+2], 16) for i in (1, 3, 5)), duration=video_clip.duration)
    
    # 오른쪽 패널 배경 클립
    right_panel_bg = ColorClip(size=(RIGHT_PANEL_WIDTH, CANVAS_HEIGHT), color=tuple(int(PANEL_COLOR[i:i+2], 16) for i in (1, 3, 5)), duration=video_clip.duration)
    right_panel_bg = right_panel_bg.set_position((RIGHT_PANEL_X_START, 0))

    final_video = CompositeVideoClip([background_clip, right_panel_bg, video_positioned])
    final_video.audio = video_clip.audio
    print("기본 레이아웃 생성 완료.")
    
    # --- 프레임 처리 함수 ---
    def draw_data_on_frame(get_frame, t):
        """
        각 비디오 프레임에 데이터 오버레이를 그리는 함수입니다.
        """
        canvas_frame_bgr = get_frame(t).astype(np.uint8)
        canvas_pil = Image.fromarray(cv2.cvtColor(canvas_frame_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(canvas_pil)

        # 둥근 모서리 패널
        right_panel_bg, panel_mask = get_rounded_panel(RIGHT_PANEL_WIDTH, CANVAS_HEIGHT, CORNER_RADIUS, tuple(int(PANEL_COLOR[i:i+2], 16) for i in (1, 3, 5)))
        canvas_pil.paste(right_panel_bg, (RIGHT_PANEL_X_START, 0), mask=panel_mask)

        # **오른쪽 패널 상단에 타이틀 추가**
        title_text = "Cat Face Net"
        title_font = ImageFont.truetype(FONT_PATH, 40)
        title_w, title_h = draw.textbbox((0, 0), title_text, font=title_font)[2:]
        title_x = RIGHT_PANEL_X_START + (RIGHT_PANEL_WIDTH - title_w) // 2
        title_y = PADDING
        draw.text((title_x, title_y), title_text, font=title_font, fill=TEXT_COLOR_RGB)

        try:
            model_detections = all_data['model'][int(t * video_clip.fps)]
            
            # **콘텐츠 블록의 상단 정렬을 위한 Y 좌표 계산**
            block_y = title_y + title_h + PADDING

            if model_detections:
                num_detections = len(model_detections)
                # 전체 블록의 너비
                right_block_width = THUMBNAIL_SIZE + SPACING + GRAPH_WIDTH + SPACING + PHOTO_SIZE
                total_content_width = (right_block_width * num_detections) + (SPACING * (num_detections - 1))
                
                # **전체 콘텐츠를 패널의 수평 중앙에 배치**
                right_start_x = RIGHT_PANEL_X_START + (RIGHT_PANEL_WIDTH - total_content_width) // 2
                
                for i, cat in enumerate(model_detections):
                    if cat and isinstance(cat, dict):
                        label, box, detected_embedding = cat.get('label'), cat.get('box'), cat.get('embedding')
                        
                        if label is not None and box and detected_embedding and 0 <= label < len(profile_data):
                            
                            # --- 오류 수정 부분 ---
                            # detected_embedding이 이중 리스트일 경우 첫 번째 요소(실제 임베딩 벡터)를 추출
                            if isinstance(detected_embedding, list) and len(detected_embedding) > 0 and isinstance(detected_embedding[0], list):
                                detected_embedding = detected_embedding[0]
                            # --- 수정 끝 ---
                            
                            current_right_block_x = right_start_x + (i * (right_block_width + SPACING))
                            
                            # **개별 세트 내에서 중앙 정렬을 위한 Y 좌표 계산**
                            set_height = max(THUMBNAIL_SIZE, GRAPH_HEIGHT, PHOTO_SIZE)
                            set_y = block_y + (i * (set_height + PADDING))
                            
                            # 썸네일
                            try:
                                original_frame_bgr = video_clip.get_frame(t).astype(np.uint8)
                                cat_crop_bgr = original_frame_bgr[box[1]:box[3], box[0]:box[2]]
                                thumb_pil = Image.fromarray(cv2.cvtColor(cat_crop_bgr, cv2.COLOR_BGR2RGB)).resize((THUMBNAIL_SIZE, THUMBNAIL_SIZE), Image.Resampling.LANCZOS).convert('RGBA')
                                thumb_y = set_y + (set_height - THUMBNAIL_SIZE) // 2
                                draw_rounded_image(canvas_pil, thumb_pil, (current_right_block_x, thumb_y), CORNER_RADIUS)
                            except Exception as e:
                                print(f"썸네일 생성 오류: {e}")

                            # 사진
                            try:
                                photo_path = os.path.join(PHOTO_PATH, f"{label}.png")
                                if os.path.exists(photo_path):
                                    photo_pil = Image.open(photo_path).resize((PHOTO_SIZE, PHOTO_SIZE), Image.Resampling.LANCZOS).convert('RGBA')
                                else:
                                    print(f"경고: 파일 '{photo_path}'를 찾을 수 없습니다. 원본 비디오에서 크롭합니다.")
                                    photo_pil = thumb_pil.copy()
                                    
                                photo_y = set_y + (set_height - PHOTO_SIZE) // 2
                                draw_rounded_image(canvas_pil, photo_pil, (current_right_block_x + THUMBNAIL_SIZE + SPACING + GRAPH_WIDTH + SPACING, photo_y), CORNER_RADIUS)
                            except Exception as e:
                                print(f"사진 생성 오류: {e}")

                            # 그래프
                            graph_img = create_line_graph_image(
                                [detected_embedding] + [p['embedding'] for p in profile_data],
                                ['#FFD700'] + [CAT_COLORS_HEX[k] for k in sorted(CAT_COLORS_HEX.keys())],
                                ['Detected'] + [p['name'] for p in profile_data],
                                (GRAPH_WIDTH, GRAPH_HEIGHT)
                            )
                            if graph_img:
                                graph_y = set_y + (set_height - GRAPH_HEIGHT) // 2
                                canvas_pil.paste(graph_img, (current_right_block_x + THUMBNAIL_SIZE + SPACING, graph_y), graph_img)

                            # **오른쪽 패널 내부에 화살표 그리기**
                            # 썸네일 -> 그래프
                            thumb_center_x = current_right_block_x + THUMBNAIL_SIZE
                            thumb_center_y = set_y + set_height // 2
                            graph_start_x = current_right_block_x + THUMBNAIL_SIZE + SPACING
                            graph_start_y = set_y + set_height // 2
                            draw_arrow((thumb_center_x, thumb_center_y), (graph_start_x, graph_start_y), draw, TEXT_COLOR_RGB)

                            # 그래프 -> 사진
                            graph_center_x = current_right_block_x + THUMBNAIL_SIZE + SPACING + GRAPH_WIDTH
                            graph_center_y = set_y + set_height // 2
                            photo_start_x = current_right_block_x + THUMBNAIL_SIZE + SPACING + GRAPH_WIDTH + SPACING
                            photo_start_y = set_y + set_height // 2
                            draw_arrow((graph_center_x, graph_center_y), (photo_start_x, photo_start_y), draw, TEXT_COLOR_RGB)

                            # **왼쪽 바운딩 박스**
                            video_scale_w = (RIGHT_PANEL_X_START) / video_clip.w
                            video_scale_h = (CANVAS_HEIGHT) / video_clip.h
                            
                            # 바운딩 박스 좌표를 영상 패널 경계 내로 클리핑
                            new_x1 = np.clip(int(box[0] * video_scale_w), 0, RIGHT_PANEL_X_START)
                            new_y1 = np.clip(int(box[1] * video_scale_h + video_y_offset), video_y_offset, video_y_offset + video_resized.h)
                            new_x2 = np.clip(int(box[2] * video_scale_w), 0, RIGHT_PANEL_X_START)
                            new_y2 = np.clip(int(box[3] * video_scale_h + video_y_offset), video_y_offset, video_y_offset + video_resized.h)
                            
                            draw.rectangle([(new_x1, new_y1), (new_x2, new_y2)], outline=BOUNDING_BOX_COLOR, width=4)
                            draw.text((new_x1 + 5, new_y1 + 5), str(i), font=label_font, fill=BOUNDING_BOX_COLOR)

        except (IndexError, TypeError): pass
        except Exception as e: print(f"프레임 {int(t * video_clip.fps)} 처리 중 오류: {e}")

        # **하단 정보 패널**
        temp = all_data['temperature'][int(t * video_clip.fps)] if len(all_data['temperature']) > int(t * video_clip.fps) else 0
        humi = all_data['humidity'][int(t * video_clip.fps)] if len(all_data['humidity']) > int(t * video_clip.fps) else 0
        dist = all_data['distance'][int(t * video_clip.fps)] if len(all_data['distance']) > int(t * video_clip.fps) else 0
        info_text = f"현재 상태: 온도 {temp}℃ | 습도 {humi}% | 거리 {dist}cm"
        info_x = RIGHT_PANEL_X_START + PADDING
        info_text_bbox = draw.textbbox((0, 0), info_text, font=text_font)
        info_height = info_text_bbox[3] - info_text_bbox[1]
        info_y = CANVAS_HEIGHT - PADDING - info_height
        draw.text((info_x, info_y), info_text, font=text_font, fill=TEXT_COLOR_RGB)
        
        return cv2.cvtColor(np.array(canvas_pil), cv2.COLOR_RGB2BGR)

# --- 메인 로직 실행 ---
if __name__ == "__main__":
    all_data = load_json(JSON_PATH)
    profile_data = load_json(PROFILE_JSON_PATH)
    if not all_data or not profile_data:
        print("필수 데이터 파일이 누락되었습니다. 프로그램을 종료합니다.")
        exit()

    video_clip = VideoFileClip(VIDEO_PATH)
    
    print("클립 로드 완료.")

    # 비디오 클립 준비
    video_resized = video_clip.resize(width=RIGHT_PANEL_X_START)
    video_y_offset = (CANVAS_HEIGHT - video_resized.h) / 2
    video_positioned = video_resized.set_position((0, video_y_offset))
    
    background_clip = ColorClip(size=(CANVAS_WIDTH, CANVAS_HEIGHT), color=tuple(int(BACKGROUND_COLOR[i:i+2], 16) for i in (1, 3, 5)), duration=video_clip.duration)
    
    # 오른쪽 패널 배경 클립
    right_panel_bg = ColorClip(size=(RIGHT_PANEL_WIDTH, CANVAS_HEIGHT), color=tuple(int(PANEL_COLOR[i:i+2], 16) for i in (1, 3, 5)), duration=video_clip.duration)
    right_panel_bg = right_panel_bg.set_position((RIGHT_PANEL_X_START, 0))

    final_video = CompositeVideoClip([background_clip, right_panel_bg, video_positioned])
    final_video.audio = video_clip.audio
    print("기본 레이아웃 생성 완료.")
    
    processed_clip = final_video.fl(draw_data_on_frame)
    print("프레임에 모든 데이터 오버레이 적용 시작...")

    processed_clip.write_videofile(OUTPUT_PATH, codec="libx264", audio_codec="aac", threads=4, preset='ultrafast')
    print(f"\n'{OUTPUT_PATH}' 파일이 성공적으로 생성되었습니다.")
