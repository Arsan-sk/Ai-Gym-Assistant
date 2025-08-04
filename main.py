import cv2
import numpy as np
import time
import poseModule as pm  # Ensure this module is correct and available

# -------------------- Global Counter State --------------------
count = 0
direction = 0  # 0: moving up, 1: moving down
plank_start_time = None



# -------------------- Utility Functions --------------------
def reset_state():
    """Reset global counters for Dumbbell Curl."""
    global count, direction
    count = 0
    direction = 0


def draw_progress_bar(img, percentage, bar_height, color):
    """Draws a vertical progress bar and percentage."""
    cv2.rectangle(img, (1180, 100), (1215, 550), color, 3)
    cv2.rectangle(img, (1180, int(bar_height)), (1215, 550), color, cv2.FILLED)
    cv2.putText(img, f'{int(percentage)}%', (1150, 80), cv2.FONT_HERSHEY_PLAIN, 3, (155, 0, 0), 3)


def draw_count_display(img, count_value):
    """Displays rep count in the corner."""
    color = (0, 0, 155) if count_value >= 10 else (155, 0, 0)
    box_width = 270 if count_value >= 10 else 200
    cv2.rectangle(img, (0, 520), (box_width, 720), (0, 255, 0), cv2.FILLED)
    cv2.putText(img, f'{int(count_value)}', (70, 650), cv2.FONT_HERSHEY_DUPLEX, 3, color, 20)


def draw_fps(img, fps):
    """Displays the current FPS."""
    cv2.putText(img, f'FPS: {int(fps)}', (20, 60), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 3)


# -------------------- Exercise Logic Functions --------------------
def dumbbell_curl(img, landmarks, detector):
    global count, direction

    if not landmarks:
        return

    angle = detector.findAngle(img, 12, 14, 16, draw=True)
    percentage = np.interp(angle, (55, 165), (100, 0))
    bar_height = np.interp(angle, (55, 165), (100, 550))

    color = (0, 0, 255)
    if percentage == 100:
        color = (0, 255, 0)
        if direction == 0:
            count += 0.5
            direction = 1
    elif percentage == 0:
        color = (0, 255, 0)
        if direction == 1:
            count += 0.5
            direction = 0

    draw_progress_bar(img, percentage, bar_height, color)
    draw_count_display(img, count)


def squats(img, landmarks, detector):
    global count, direction
    if not landmarks:
        return

    # Right leg (hip, knee, ankle)
    angle = detector.findAngle(img, 24, 26, 28, draw=True)

    per = np.interp(angle, (190, 285), (0, 100))     # 0% at bottom, 100% at top
    bar = np.interp(angle, (190, 285), (550, 100))   # draw bar moving up as angle increases

    color = (0, 0, 255)
    if per == 100:
        color = (0, 255, 0)
        if direction == 0:
            count += 0.5
            direction = 1
    elif per == 0:
        color = (0, 255, 0)
        if direction == 1:
            count += 0.5
            direction = 0

    draw_progress_bar(img, per, bar, color)
    draw_count_display(img, count)

def pushups(img, landmarks, detector):
    global count, direction
    if not landmarks:
        return

    # Elbow angle: shoulder–elbow–wrist
    angle = detector.findAngle(img, 12, 14, 16, draw=True)

    per = np.interp(angle, (60, 160), (100, 0))  # 60° = push down, 160° = up
    bar = np.interp(angle, (60, 160), (100, 550))

    color = (0, 0, 255)
    if per == 100:
        color = (0, 255, 0)
        if direction == 0:
            count += 0.5
            direction = 1
    elif per == 0:
        color = (0, 255, 0)
        if direction == 1:
            count += 0.5
            direction = 0

    draw_progress_bar(img, per, bar, color)
    draw_count_display(img, count)


# Plank logic
def plank(img, landmarks, detector):
    global plank_start_time

    if not landmarks:
        plank_start_time = None  # reset if person not detected
        return

    # Track angle between shoulder–hip–knee
    angle = detector.findAngle(img, 12, 24, 26, draw=True)

    if 165 <= angle <= 185:
        if plank_start_time is None:
            plank_start_time = time.time()
        elapsed = time.time() - plank_start_time
        color = (0, 255, 0)
    else:
        plank_start_time = None
        elapsed = 0
        color = (0, 0, 255)

    # Draw always-full progress bar (plank is time-based)
    draw_progress_bar(img, 100, 100, color)

    # Format elapsed time as MM:SS
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    time_display = f"{minutes:02d}:{seconds:02d}"

    # Draw time on green box (top-left)
    cv2.rectangle(img, (0, 520), (270, 720), (0, 255, 0), cv2.FILLED)
    cv2.putText(img, time_display, (30, 650), cv2.FONT_HERSHEY_DUPLEX, 2, (0, 0, 0), 4)


# -------------------- Core Video Processing Loop --------------------
def run_exercise(choice, video_source):
    if video_source == 0:
        cap = cv2.VideoCapture(0)  # Use 0 for webcam, or replace with video file path
        cap.set(3, 1280)  # Set width
        cap.set(4, 720)   # Set height
    else:
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            print("Error: Could not open video source.")
            return
        cap.set(3, 1280)  # Set width
        cap.set(4, 720)   # Set height  
        

    detector = pm.poseDetector()
    prev_time = 0

    if choice:
        reset_state()

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to capture video.")
            break

        img = detector.findPose(img, draw=False)
        landmarks = detector.getPosition(img, draw=False)

        if choice == 1:
            dumbbell_curl(img, landmarks, detector)
        elif choice == 2:
            squats(img, landmarks, detector)
        elif choice == 3:
            pushups(img, landmarks, detector)
        elif choice == 4:
            plank(img, landmarks, detector)

        # Calculate and display FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time
        draw_fps(img, fps)

        cv2.imshow('Exercise Tracker', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# -------------------- Main Menu --------------------
def main_menu():
    while True:
        print("\n|| Personal AI Gym Assistant ||")
        print("=" * 40)
        print("Available Modes :")
        print("1. Real-time (Webcam)")
        print("2. Video File")
        print("3. Quit")
        print("=" * 40)

        try:
            mode = int(input("Select mode (1–3): "))
        except ValueError:
            print("Invalid input. Please enter a number.")
            continue

        if mode == 1 :
            video_source = 0
        elif mode == 2 :
            video_source = input("Enter video file path: ")
        elif mode == 3:
            print("Goodbye!")
            break
        else:
            print("Invalid mode selected.")


        print("=" * 40)
        print("1. Dumbbell Curl")
        print("2. Squats")
        print("3. Push Ups")
        print("4. Plank")
        print("5. Quit")
        print("=" * 40)

        try:
            choice = int(input("Select an exercise (1–5): "))
        except ValueError:
            print("Invalid input. Please enter a number.")
            continue

        if choice == 5:
            print("Goodbye!")
            break
        elif 1 <= choice <= 4:
            exercise_names = {1: "Dumbbell Curl", 2: "Squats", 3: "Push Ups", 4: "Plank"}
            print(f"\nStarting {exercise_names[choice]}... Press 'q' to quit.\n")
            run_exercise(choice, video_source)
        else:
            print("Invalid selection. Try again.")

# -------------------- Entry Point --------------------
if __name__ == "__main__":
    main_menu()
