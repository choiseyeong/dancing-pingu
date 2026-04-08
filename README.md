# Dancing Pingu 🐧

![Image](https://github.com/user-attachments/assets/d5ee0e08-410a-4f4d-ac33-9317c8a1ce97)

> 체스판 위에서 춤추는 Pingu AR 프로그램입니다.</br>
카메라 캘리브레이션과 평면 호모그래피를 이용해 체스판 위 고정된 위치에</br>
춤추는 핑구와 핑구의 이글루가 실제로 놓여 있는 것처럼 오버레이합니다!

---

## 1. 기능

- 체스판 영상을 이용한 **카메라 캘리브레이션** (렌즈 왜곡 보정)
- **PnP 알고리즘**으로 매 프레임 카메라 포즈(위치와 방향) 추정
- **Planar Homography**로 GIF/이미지를 체스판 좌표계에 정확히 투영
- 체스판 끝에 이글루 배경 벽 수직 오버레이
- 체스판 중앙에서 핑구 GIF 무한 재생
- 결과를 .mp4 파일로 저장

## 2. 데모

### ▼ Original Video (광각 촬영)
<img src="https://github.com/user-attachments/assets/6b53feb2-6d98-49cf-9775-0767fb307235" width="700"/>


### ▼ Result Video
<img src="https://github.com/user-attachments/assets/5045b022-4d56-4691-9e15-1cd6caa13a6e" width="700"/>



## 3. 실행 방법

**의존성 설치**
```bash
pip install opencv-python numpy Pillow
```

**실행**
```bash
python dancing_pingu.py
```

캘리브레이션 JSON이 없으면 자동으로 캘리브레이션을 먼저 수행합니다.

## 4. 파라미터 조정

파라미터 값을 수정하여 핑구 혹은 배경의 위치를 줄이거나 키울 수 있습니다.

| 변수 | 설명 | 기본값 |
|---|---|---|
| `BOARD_SIZE` | 체스판 내부 코너 수 | `(7, 5)` |
| `SQUARE_SIZE` | 한 칸 크기 (미터) | `0.025` |
| `PINGU_CX/CY` | 핑구 위치 (칸 단위) | 중앙 |
| `PINGU_W/H` | 핑구 빌보드 크기 | `2.5 / 5.0 칸` |
| `IGLOO_H` | 배경 벽 높이 | `6.0 칸` |

## 5. 기술 스택

- Python >= 3.7
- OpenCV >= 4.0
- NumPy >= 1.17
- Pillow >= 6.0

## 6. 사용 이미지 출처
* pingu.gif: https://giphy.com/stickers/pingu-dance-happy-shuffle-jFPYTzMfr7eoBwKakU
* igloo.png: https://pingu.fandom.com/wiki/Pingi%27s_Igloo
