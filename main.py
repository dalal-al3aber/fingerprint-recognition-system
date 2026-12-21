import cv2

import numpy as np

import os

import csv

import tkinter as tk



from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

import matplotlib.pyplot as plt



# ==================================================

# CONFIGURATION

# ==================================================



RATIO = 0.80

K_HARRIS = 0.04

MIN_INLIERS = 50

IMAGE_SIZE = 500

MAX_POINTS = 700

HARRIS_THRESHOLD = 0.01

RANSAC_THRESHOLD = 5.0



BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_DIR = os.path.join(BASE_DIR, "database")

RESULT_DIR = os.path.join(BASE_DIR, "results")



os.makedirs(DB_DIR, exist_ok=True)

os.makedirs(RESULT_DIR, exist_ok=True)



BG = "#1e1e2e"

PANEL = "#313244"

WHITE = "#ffffff"

BLUE = "#89b4fa"

GREEN = "#a6e3a1"

RED = "#f38ba8"

YELLOW = "#f9e2af"

PURPLE = "#cba6f7"

TEXT = "#cdd6f4"



# ==================================================

# 1. IMAGE PREPROCESSING

# ==================================================



def preprocess_image(img):



    if img is None:

        return None



    if img.ndim == 3:

        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)



    h, w = img.shape



    if h < 1 or w < 1:

        return None



    scale = IMAGE_SIZE / max(h, w)



    new_w = max(1, int(w * scale))

    new_h = max(1, int(h * scale))



    interpolation = (

        cv2.INTER_AREA if scale < 1

        else cv2.INTER_CUBIC

    )



    img = cv2.resize(

        img,

        (new_w, new_h),

        interpolation=interpolation

    )



    clahe = cv2.createCLAHE(

        clipLimit=2.0,

        tileGridSize=(8, 8)

    )



    return clahe.apply(img)



def preprocess(path):



    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)



    return preprocess_image(img)



# ==================================================

# 2. MANUAL HARRIS CORNER DETECTOR

# ==================================================



def harris_manual(gray):



    if gray is None or gray.ndim != 2:

        raise ValueError("Grayscale image required.")



    gray32 = gray.astype(np.float32) / 255.0



    Ix = cv2.Sobel(

        gray32, cv2.CV_32F, 1, 0, ksize=3

    )



    Iy = cv2.Sobel(

        gray32, cv2.CV_32F, 0, 1, ksize=3

    )



    Ixx = Ix * Ix

    Iyy = Iy * Iy

    Ixy = Ix * Iy



    Sxx = cv2.GaussianBlur(Ixx, (5, 5), 1.0)

    Syy = cv2.GaussianBlur(Iyy, (5, 5), 1.0)

    Sxy = cv2.GaussianBlur(Ixy, (5, 5), 1.0)



    determinant = Sxx * Syy - Sxy * Sxy

    trace = Sxx + Syy



    R = determinant - K_HARRIS * trace ** 2



    return np.nan_to_num(R)



# ==================================================

# 3. HARRIS KEYPOINT DETECTION

# ==================================================



def get_harris_keypoints(gray):



    R = harris_manual(gray)



    if R.max() <= 0:

        return [], R



    threshold = HARRIS_THRESHOLD * R.max()



    dilated = cv2.dilate(

        R, np.ones((7, 7), np.uint8)

    )



    peaks = (R == dilated) & (R > threshold)



    coords = np.argwhere(peaks)



    if len(coords) == 0:

        return [], R



    values = R[coords[:, 0], coords[:, 1]]



    order = np.argsort(values)[::-1]



    keypoints = []



    h, w = gray.shape



    for idx in order:



        y, x = coords[idx]



        if x < 8 or y < 8:

            continue



        if x >= w - 8 or y >= h - 8:

            continue



        kp = cv2.KeyPoint(

            float(x),

            float(y),

            16.0

        )



        kp.response = float(R[y, x])



        keypoints.append(kp)



        if len(keypoints) >= MAX_POINTS:

            break



    return keypoints, R



# ==================================================

# 4. FEATURE ORIENTATION

# ==================================================



def assign_orientation(gray, keypoints):



    gray32 = gray.astype(np.float32)



    gx = cv2.Sobel(

        gray32, cv2.CV_32F, 1, 0, ksize=3

    )



    gy = cv2.Sobel(

        gray32, cv2.CV_32F, 0, 1, ksize=3

    )



    magnitude, angle = cv2.cartToPolar(

        gx, gy, angleInDegrees=True

    )



    oriented = []



    h, w = gray.shape



    for kp in keypoints:



        x, y = map(int, kp.pt)



        radius = 12

        sigma = 6.0



        x1 = max(0, x - radius)

        x2 = min(w, x + radius + 1)



        y1 = max(0, y - radius)

        y2 = min(h, y + radius + 1)



        mag = magnitude[y1:y2, x1:x2]

        ang = angle[y1:y2, x1:x2]



        yy, xx = np.mgrid[y1:y2, x1:x2]



        weights = np.exp(

            -((xx - x)**2 + (yy - y)**2)

            / (2 * sigma**2)

        )



        weighted_mag = mag * weights



        bins = (

            np.floor(ang / 10.0).astype(int)

            % 36

        )



        hist = np.bincount(

            bins.ravel(),

            weights=weighted_mag.ravel(),

            minlength=36

        )



        hist = (

            np.roll(hist, 1)

            + 2 * hist

            + np.roll(hist, -1)

        ) / 4.0



        peak = int(np.argmax(hist))



        left = hist[(peak - 1) % 36]

        center = hist[peak]

        right = hist[(peak + 1) % 36]



        denominator = left - 2 * center + right



        offset = 0.0



        if abs(denominator) > 1e-8:

            offset = 0.5 * (

                left - right

            ) / denominator



        orientation = (

            (peak + 0.5 + offset) * 10.0

        ) % 360.0



        new_kp = cv2.KeyPoint(

            float(x),

            float(y),

            16.0,

            float(orientation),

            kp.response,

            0,

            -1

        )



        oriented.append(new_kp)



    return oriented



# ==================================================

# 5. SIFT DESCRIPTORS

# ==================================================



def extract_sift(gray):



    keypoints, R = get_harris_keypoints(gray)



    if not keypoints:

        return [], None, R



    keypoints = assign_orientation(

        gray, keypoints

    )



    sift = cv2.SIFT_create()



    keypoints, descriptors = sift.compute(

        gray, keypoints

    )



    # Descriptor L2 normalization



    if descriptors is not None:



        descriptors = descriptors.astype(

            np.float32

        )



        norms = np.linalg.norm(

            descriptors,

            axis=1,

            keepdims=True

        )



        descriptors = descriptors / np.maximum(

            norms, 1e-7

        )



    return keypoints, descriptors, R



# ==================================================

# 6. FEATURE MATCHING

# ==================================================



def match_images(desc1, desc2, kp1, kp2):



    if desc1 is None or desc2 is None:

        return 0, [], 0



    if len(desc1) < 1 or len(desc2) < 2:

        return 0, [], 0



    matcher = cv2.BFMatcher(cv2.NORM_L2)



    raw_matches = matcher.knnMatch(

        desc1, desc2, k=2

    )



    good_matches = []



    # Lowe's nearest-neighbor ratio test



    for pair in raw_matches:



        if len(pair) != 2:

            continue



        m, n = pair



        if m.distance < RATIO * n.distance:

            good_matches.append(m)



    verified = []



    # RANSAC geometric verification



    if len(good_matches) >= 4:



        src = np.float32([

            kp1[m.queryIdx].pt

            for m in good_matches

        ]).reshape(-1, 1, 2)



        dst = np.float32([

            kp2[m.trainIdx].pt

            for m in good_matches

        ]).reshape(-1, 1, 2)



        try:



            H, mask = cv2.findHomography(

                src,

                dst,

                cv2.RANSAC,

                RANSAC_THRESHOLD

            )



            if H is not None and mask is not None:



                verified = [

                    m for m, flag

                    in zip(good_matches, mask.ravel())

                    if flag

                ]



        except cv2.error:

            pass



    return (

        len(good_matches),

        verified,

        len(verified)

    )



# ==================================================

# 7. IDENTITY LABEL

# ==================================================



def get_identity(path):



    name = os.path.basename(path)



    stem = os.path.splitext(name)[0]



    return stem.split("_")[0].lower()



# ==================================================

# 8. ROTATION AND LIGHTING

# ==================================================



def rotate_image(img, angle):



    h, w = img.shape



    center = (w / 2, h / 2)



    M = cv2.getRotationMatrix2D(

        center, angle, 1.0

    )



    cos = abs(M[0, 0])

    sin = abs(M[0, 1])



    new_w = int(h * sin + w * cos)

    new_h = int(h * cos + w * sin)



    M[0, 2] += new_w / 2 - center[0]

    M[1, 2] += new_h / 2 - center[1]



    return cv2.warpAffine(

        img,

        M,

        (new_w, new_h),

        borderValue=255

    )



def change_lighting(img, factor):



    result = img.astype(np.float32) * factor



    return np.clip(

        result, 0, 255

    ).astype(np.uint8)



# ==================================================

# 9. MATCH VISUALIZATION

# ==================================================



def create_match_image(

    img1, kp1, img2, kp2, matches

):



    return cv2.drawMatches(

        img1,

        kp1,

        img2,

        kp2,

        matches[:60],

        None,

        matchColor=(0, 255, 0),

        singlePointColor=(255, 0, 0),

        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS

    )



def save_image(name, img):



    path = os.path.join(RESULT_DIR, name)



    cv2.imwrite(path, img)



# ==================================================

# 10. GRAPHICAL USER INTERFACE

# ==================================================



class App:



    def __init__(self, root):



        self.root = root



        root.title(

            "ECE 684 - Fingerprint Matching System"

        )



        root.configure(bg=BG)



        sw = root.winfo_screenwidth()

        sh = root.winfo_screenheight()



        w = min(int(sw * 0.95), 1450)

        h = min(int(sh * 0.90), 900)



        x = max(0, (sw - w) // 2)

        y = max(0, (sh - h) // 2)



        root.geometry(

            f"{w}x{h}+{x}+{y}"

        )



        root.minsize(

            min(700, w),

            min(480, h)

        )



        self.test_path = None

        self.test_img = None



        self.kp_test = []

        self.desc_test = None

        self.R_test = None



        self.last_scores = []

        self.last_best = None

        self.best_data = None

        self.best_score = -1



        self.original_display = None

        self.test_display = None



        self.resize_job = None



        # HEADER



        header = tk.Frame(root, bg=BG)

        header.pack(fill="x", pady=5)



        tk.Label(

            header,

            text="Fingerprint Matching System",

            font=("Arial", 20, "bold"),

            bg=BG,

            fg=WHITE

        ).pack()



        tk.Label(

            header,

            text="ECE 684 | Harris + SIFT + RANSAC",

            font=("Arial", 11),

            bg=BG,

            fg=GREEN

        ).pack(pady=3)



        # BUTTONS



        btn_frame = tk.Frame(root, bg=BG)



        btn_frame.pack(

            fill="x", padx=8, pady=6

        )



        buttons = [

            ("1. Choose Test", self.choose_test, BLUE),

            ("2. Run Matching", self.run_matching, GREEN),

            ("3. Harris Map", self.show_harris, YELLOW),

            ("4. ROC Curve", self.show_roc, PURPLE),

            ("5. Robustness", self.test_robustness, BLUE),

            ("Clear", self.clear_all, RED)

        ]



        for i, (name, command, color) in enumerate(buttons):



            btn_frame.columnconfigure(i, weight=1)



            tk.Button(

                btn_frame,

                text=name,

                command=command,

                bg=color,

                fg="#11111b",

                font=("Arial", 10, "bold"),

                relief="flat",

                cursor="hand2",

                padx=3,

                pady=7

            ).grid(

                row=0,

                column=i,

                sticky="ew",

                padx=3

            )



        # IMAGE PANELS



        self.img_frame = tk.Frame(root, bg=BG)



        self.img_frame.pack(

            fill="both",

            expand=True,

            padx=10,

            pady=5

        )



        self.img_frame.columnconfigure(0, weight=1)

        self.img_frame.columnconfigure(1, weight=1)

        self.img_frame.rowconfigure(0, weight=1)



        self.original_panel = tk.Frame(

            self.img_frame, bg=PANEL

        )



        self.original_panel.grid(

            row=0, column=0,

            sticky="nsew", padx=4

        )



        tk.Label(

            self.original_panel,

            text="ORIGINAL / TEST IMAGE",

            bg=PANEL,

            fg=BLUE,

            font=("Arial", 11, "bold")

        ).pack(fill="x", pady=4)



        self.lbl_original = tk.Label(

            self.original_panel,

            text="Choose a fingerprint image",

            bg=PANEL,

            fg=WHITE

        )



        self.lbl_original.pack(

            fill="both", expand=True

        )



        self.test_panel = tk.Frame(

            self.img_frame, bg=PANEL

        )



        self.test_panel.grid(

            row=0, column=1,

            sticky="nsew", padx=4

        )



        tk.Label(

            self.test_panel,

            text="FEATURES / BEST MATCH",

            bg=PANEL,

            fg=GREEN,

            font=("Arial", 11, "bold")

        ).pack(fill="x", pady=4)



        self.lbl_test = tk.Label(

            self.test_panel,

            text="Feature detection",

            bg=PANEL,

            fg=WHITE

        )



        self.lbl_test.pack(

            fill="both", expand=True

        )



        # RESULT



        self.result_label = tk.Label(

            root,

            text="Choose a test image to start...",

            font=("Arial", 13, "bold"),

            bg=BG,

            fg=WHITE,

            wraplength=w - 30

        )



        self.result_label.pack(

            fill="x", padx=10, pady=5

        )



        # DETAILS



        result_frame = tk.Frame(root, bg=BG)



        result_frame.pack(

            fill="x", padx=12, pady=5

        )



        self.detail_text = tk.Text(

            result_frame,

            height=5,

            bg=PANEL,

            fg=TEXT,

            font=("Consolas", 10),

            relief="flat",

            wrap="word"

        )



        scrollbar = ttk.Scrollbar(

            result_frame,

            command=self.detail_text.yview

        )



        self.detail_text.configure(

            yscrollcommand=scrollbar.set

        )



        scrollbar.pack(side="right", fill="y")



        self.detail_text.pack(

            side="left",

            fill="x",

            expand=True

        )



        self.detail_text.configure(state="disabled")



        self.status = tk.Label(

            root,

            text="Ready | Harris + SIFT",

            bg="#181825",

            fg=GREEN,

            anchor="w",

            font=("Arial", 9)

        )



        self.status.pack(fill="x")



        root.bind("<Configure>", self.on_resize)



    # ==============================================

    # RESIZE DISPLAY

    # ==============================================



    def on_resize(self, event):



        if event.widget != self.root:

            return



        if self.resize_job is not None:

            self.root.after_cancel(self.resize_job)



        self.resize_job = self.root.after(

            150, self.refresh_images

        )



    def refresh_images(self):



        self.resize_job = None



        if self.original_display is not None:



            self.show_cv_image(

                self.lbl_original,

                self.original_display

            )



        if self.test_display is not None:



            self.show_cv_image(

                self.lbl_test,

                self.test_display

            )



    def show_cv_image(self, label, img):



        if img is None:

            return



        if img.ndim == 2:



            rgb = cv2.cvtColor(

                img, cv2.COLOR_GRAY2RGB

            )



        else:



            rgb = cv2.cvtColor(

                img, cv2.COLOR_BGR2RGB

            )



        pil = Image.fromarray(rgb)



        max_w = label.winfo_width() - 12

        max_h = label.winfo_height() - 12



        if max_w < 20 or max_h < 20:

            return



        scale = min(

            max_w / pil.width,

            max_h / pil.height

        )



        new_w = max(1, int(pil.width * scale))

        new_h = max(1, int(pil.height * scale))



        pil = pil.resize(

            (new_w, new_h),

            Image.Resampling.LANCZOS

        )



        photo = ImageTk.PhotoImage(pil)



        label.configure(image=photo, text="")

        label.image = photo



    def set_details(self, text):



        self.detail_text.configure(state="normal")



        self.detail_text.delete("1.0", tk.END)



        self.detail_text.insert(tk.END, text)



        self.detail_text.configure(state="disabled")



    # ==============================================

    # CHOOSE TEST IMAGE

    # ==============================================



    def choose_test(self):



        path = filedialog.askopenfilename(

            title="Choose Test Fingerprint",

            filetypes=[

                (

                    "Image Files",

                    "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"

                ),

                ("All Files", "*.*")

            ]

        )



        if not path:

            return



        try:



            img = preprocess(path)



            if img is None:



                messagebox.showerror(

                    "Error",

                    "Cannot read selected image."

                )



                return



            self.status.config(

                text="Extracting Harris and SIFT features..."

            )



            self.root.update_idletasks()



            kp, desc, R = extract_sift(img)



            self.test_path = path

            self.test_img = img



            self.kp_test = kp

            self.desc_test = desc

            self.R_test = R



            self.last_scores = []

            self.last_best = None

            self.best_data = None

            self.best_score = -1



            self.original_display = cv2.cvtColor(

                img, cv2.COLOR_GRAY2BGR

            )



            vis = self.original_display.copy()



            for point in kp:



                x, y = map(int, point.pt)



                cv2.circle(

                    vis,

                    (x, y),

                    2,

                    (0, 255, 0),

                    1

                )



            self.test_display = vis



            self.refresh_images()



            self.result_label.config(

                text=(

                    f"Loaded: {os.path.basename(path)}"

                    f" | Keypoints: {len(kp)}"

                ),

                fg=BLUE

            )



            self.set_details(

                "Image loaded successfully.\n"

                "Manual Harris detection: Complete\n"

                "Feature orientation: Complete\n"

                "SIFT + L2 normalization: Complete\n"

                "Press Run Matching."

            )



            self.status.config(

                text="Test fingerprint ready"

            )



        except Exception as e:



            messagebox.showerror(

                "Feature Extraction Error", str(e)

            )



    # ==============================================

    # RUN MATCHING

    # ==============================================



    def run_matching(self):



        if self.test_img is None:



            messagebox.showwarning(

                "Warning",

                "Choose a test image first!"

            )



            return



        files = [



            f for f in sorted(os.listdir(DB_DIR))



            if f.lower().endswith(

                (".png", ".jpg", ".jpeg",

                 ".bmp", ".tif", ".tiff")

            )



        ]



        if not files:



            messagebox.showwarning(

                "Database",

                "No fingerprint images in database."

            )



            return



        self.last_scores = []

        self.best_data = None

        self.last_best = None

        self.best_score = -1



        results = []



        test_identity = get_identity(

            self.test_path

        )



        self.result_label.config(

            text="Matching in progress...",

            fg=YELLOW

        )



        self.root.update_idletasks()



        for i, fname in enumerate(files):



            path = os.path.join(DB_DIR, fname)



            self.status.config(

                text=f"Processing {i+1}/{len(files)}: {fname}"

            )



            self.root.update_idletasks()



            # Avoid comparing the same file to itself



            if os.path.abspath(path) == os.path.abspath(

                self.test_path

            ):

                continue



            try:



                db_img = preprocess(path)



                if db_img is None:

                    continue



                kp_db, desc_db, _ = extract_sift(

                    db_img

                )



                n_good, verified, inliers = match_images(

                    self.desc_test,

                    desc_db,

                    self.kp_test,

                    kp_db

                )



                # Ground truth independent of matching



                genuine = (

                    get_identity(path) == test_identity

                )



                label = "Genuine" if genuine else "Impostor"



                self.last_scores.append(

                    (fname, inliers, int(genuine))

                )



                results.append(

                    f"{fname} | {label} | "

                    f"Good: {n_good} | Inliers: {inliers}"

                )



                if inliers > self.best_score:



                    self.best_score = inliers

                    self.last_best = fname



                    self.best_data = (

                        db_img, kp_db, verified

                    )



            except Exception as e:



                results.append(

                    f"{fname} | Error: {str(e)}"

                )



        if self.last_best is None:



            self.result_label.config(

                text="No valid database images.",

                fg=RED

            )



            self.set_details("\n".join(results))



            return



        if self.best_score >= MIN_INLIERS:



            self.result_label.config(

                text=(

                    f"MATCH: {self.last_best}"

                    f" | Inliers: {self.best_score}"

                ),

                fg=GREEN

            )



        else:



            self.result_label.config(

                text=(

                    f"NO MATCH | Best: {self.last_best}"

                    f" | Inliers: {self.best_score}"

                ),

                fg=RED

            )



        self.set_details("\n".join(results))



        self.save_scores()



        self.show_match_figure()



        self.status.config(

            text="Matching completed | Results saved"

        )



    # ==============================================

    # SAVE SCORES

    # ==============================================



    def save_scores(self):



        path = os.path.join(

            RESULT_DIR, "matching_scores.csv"

        )



        with open(

            path, "w", newline="", encoding="utf-8"

        ) as f:



            writer = csv.writer(f)



            writer.writerow([

                "Database_Image",

                "RANSAC_Inliers",

                "Ground_Truth"

            ])



            writer.writerows(self.last_scores)



    # ==============================================

    # MATCH VISUALIZATION

    # ==============================================



    def show_match_figure(self):



        if self.best_data is None:

            return



        db_img, kp_db, verified = self.best_data



        match_img = create_match_image(

            self.test_img,

            self.kp_test,

            db_img,

            kp_db,

            verified

        )



        save_image("output_match.png", match_img)



        # Display the actual database image on right



        self.test_display = db_img.copy()



        self.refresh_images()



        rgb = cv2.cvtColor(

            match_img, cv2.COLOR_BGR2RGB

        )



        fig, ax = plt.subplots(figsize=(12, 6))



        ax.imshow(rgb)



        ax.set_title(

            f"Test vs Best Match: {self.last_best}\n"

            f"RANSAC Inliers = {self.best_score}"

        )



        ax.axis("off")



        fig.tight_layout()



        fig.savefig(

            os.path.join(

                RESULT_DIR, "best_match_figure.png"

            ),

            dpi=300

        )



        plt.show()



    # ==============================================

    # HARRIS RESPONSE MAP

    # ==============================================



    def show_harris(self):



        if self.R_test is None:



            messagebox.showwarning(

                "Warning",

                "Choose a test image first!"

            )



            return



        R_show = np.maximum(self.R_test, 0)



        limit = np.percentile(R_show, 99)



        R_show = np.clip(

            R_show, 0, max(limit, 1e-7)

        )



        fig, axes = plt.subplots(

            1, 2, figsize=(11, 5)

        )



        axes[0].imshow(self.test_img, cmap="gray")

        axes[0].set_title("Test Fingerprint")

        axes[0].axis("off")



        axes[1].imshow(R_show, cmap="jet")

        axes[1].set_title("Manual Harris Response")

        axes[1].axis("off")



        fig.tight_layout()



        fig.savefig(

            os.path.join(

                RESULT_DIR, "harris_response.png"

            ),

            dpi=300

        )



        plt.show()



    # ==============================================

    # ROC CURVE + AUC

    # ==============================================



    def show_roc(self):



        if not self.last_scores:



            messagebox.showwarning(

                "ROC",

                "Run matching first!"

            )



            return



        genuine = [

            score for name, score, label

            in self.last_scores if label == 1

        ]



        impostor = [

            score for name, score, label

            in self.last_scores if label == 0

        ]



        if not genuine or not impostor:



            messagebox.showwarning(

                "ROC",

                "ROC requires genuine and impostor samples.\n"

                "Check fingerprint identity filenames."

            )



            return



        scores = genuine + impostor



        thresholds = [

            float("inf")

        ] + sorted(

            set(scores), reverse=True

        )



        tpr = []

        fpr = []



        for threshold in thresholds:



            tp = sum(

                s >= threshold for s in genuine

            )



            fp = sum(

                s >= threshold for s in impostor

            )



            tpr.append(tp / len(genuine))

            fpr.append(fp / len(impostor))



        auc = sum(



            (fpr[i] - fpr[i-1])

            * (tpr[i] + tpr[i-1]) / 2



            for i in range(1, len(fpr))



        )



        fig, ax = plt.subplots(figsize=(7, 5))



        ax.plot(

            fpr, tpr,

            marker="o",

            linewidth=2,

            label=f"ROC (AUC = {auc:.3f})"

        )



        ax.plot(

            [0, 1], [0, 1],

            "--",

            label="Random"

        )



        ax.set_xlabel("False Positive Rate")

        ax.set_ylabel("True Positive Rate")



        ax.set_title(

            "ROC Curve - Fingerprint Matching"

        )



        ax.set_xlim(0, 1)

        ax.set_ylim(0, 1.05)



        ax.legend()

        ax.grid(True, alpha=0.3)



        fig.tight_layout()



        fig.savefig(

            os.path.join(

                RESULT_DIR, "roc_curve.png"

            ),

            dpi=300

        )



        plt.show()



        messagebox.showinfo(

            "ROC Results",

            f"AUC = {auc:.3f}\n"

            f"Genuine samples: {len(genuine)}\n"

            f"Impostor samples: {len(impostor)}\n\n"

            "ROC curve saved in results folder."

        )



    # ==============================================

    # ROTATION AND LIGHTING ROBUSTNESS

    # ==============================================



    def test_robustness(self):



        if self.test_img is None:



            messagebox.showwarning(

                "Warning",

                "Choose a test image first!"

            )



            return



        if self.best_data is None:



            messagebox.showwarning(

                "Warning",

                "Run matching first!"

            )



            return



        db_img, kp_db, _ = self.best_data



        _, desc_db, _ = extract_sift(db_img)



        if desc_db is None:



            messagebox.showwarning(

                "Warning",

                "No reference descriptors."

            )



            return



        tests = [

            ("Original", self.test_img.copy()),

            ("Rotation 15", rotate_image(self.test_img, 15)),

            ("Rotation 30", rotate_image(self.test_img, 30)),

            ("Rotation 45", rotate_image(self.test_img, 45)),

            ("Rotation 90", rotate_image(self.test_img, 90)),

            ("Low Light", change_lighting(self.test_img, 0.6)),

            ("High Light", change_lighting(self.test_img, 1.4))

        ]



        results = []



        self.status.config(

            text="Running robustness tests..."

        )



        self.root.update_idletasks()



        for name, img in tests:



            processed = preprocess_image(img)



            kp, desc, _ = extract_sift(processed)



            good, verified, inliers = match_images(

                desc,

                desc_db,

                kp,

                kp_db

            )



            results.append(

                (name, len(kp), good, inliers)

            )



        # Save numerical results



        csv_path = os.path.join(

            RESULT_DIR, "robustness_results.csv"

        )



        with open(

            csv_path, "w", newline="", encoding="utf-8"

        ) as f:



            writer = csv.writer(f)



            writer.writerow([

                "Test",

                "Keypoints",

                "Good_Matches",

                "RANSAC_Inliers"

            ])



            writer.writerows(results)



        # Plot results



        names = [r[0] for r in results]

        values = [r[3] for r in results]



        fig, ax = plt.subplots(figsize=(10, 5))



        ax.bar(names, values)



        ax.set_ylabel("RANSAC Inliers")



        ax.set_title(

            "Rotation and Lighting Robustness"

        )



        ax.tick_params(axis="x", rotation=25)



        ax.grid(True, axis="y", alpha=0.3)



        fig.tight_layout()



        fig.savefig(

            os.path.join(

                RESULT_DIR, "robustness_tests.png"

            ),

            dpi=300

        )



        self.set_details(

            "\n".join(

                f"{name} | KP: {kp} | "

                f"Good: {good} | Inliers: {inliers}"

                for name, kp, good, inliers in results

            )

        )



        self.status.config(

            text="Robustness tests completed"

        )



        plt.show()



    # ==============================================

    # CLEAR ALL

    # ==============================================



    def clear_all(self):



        self.test_path = None

        self.test_img = None



        self.kp_test = []

        self.desc_test = None

        self.R_test = None



        self.last_scores = []

        self.last_best = None

        self.best_data = None

        self.best_score = -1



        self.original_display = None

        self.test_display = None



        self.lbl_original.configure(

            image="",

            text="Choose a fingerprint image"

        )



        self.lbl_original.image = None



        self.lbl_test.configure(

            image="",

            text="Feature detection"

        )



        self.lbl_test.image = None



        self.result_label.config(

            text="Choose a test image to start...",

            fg=WHITE

        )



        self.set_details("")



        self.status.config(text="Ready")



# ==================================================

# MAIN

# ==================================================



if __name__ == "__main__":



    root = tk.Tk()



    app = App(root)



    root.mainloop()