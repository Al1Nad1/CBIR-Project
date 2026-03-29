import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk, ImageOps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import threading
import os
import numpy as np

from src.engine import FeatureExtractor
from src.clip_engine import ClipEngine
from src.mock_backend import MockDatabaseService
from src.visualization import create_advanced_plot

COLORS = {
    "bg_dark": "#2c3e50", 
    "bg_light": "#ecf0f1", 
    "accent": "#2980b9", 
    "danger": "#e74c3c", # Red for Delete buttons
    "success": "#27ae60", # Green for Add buttons
    "text_white": "#ffffff"
}

class ModernCBIRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Enterprise CBIR | ResNet + CLIP + LSH + CRUD")
        self.root.geometry("1280x800")
        self.root.configure(bg=COLORS["bg_light"])
        
        self.current_query_vec = None
        self.search_mode = "resnet"
        self.last_search_query = None # Remember last search to refresh UI after delete
        self.last_search_is_txt = False
        
        self.ext_res = FeatureExtractor()
        self.ext_clip = ClipEngine()
        self.db = MockDatabaseService()
        
        self.setup_ui()

    def setup_ui(self):
        # --- MacOS : Force custom colors for buttons ---
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
            
        style.configure("Add.TButton", background=COLORS["success"], foreground="white", font=("Helvetica", 10, "bold"))
        style.configure("Del.TButton", background=COLORS["danger"], foreground="white", font=("Helvetica", 10, "bold"))
        
        sidebar = tk.Frame(self.root, bg=COLORS["bg_dark"], width=300)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        
        tk.Label(sidebar, text="VISUAL SEARCH", bg=COLORS["bg_dark"], fg="white", 
                 font=("Helvetica", 18, "bold")).pack(pady=(20, 5))
                 
        # --- CRUD: Add to Database Button ---
        btn_add = ttk.Button(sidebar, text="➕ Add Image to Database", 
                             style="Add.TButton", command=self.add_to_db_ui)
        btn_add.pack(pady=10, padx=20, fill="x")

        # Selectors
        tk.Label(sidebar, text="Algorithm:", bg=COLORS["bg_dark"], fg="#bdc3c7").pack(pady=(10,0))
        self.mode_var = tk.StringVar(value="Image (ResNet18)")
        self.mode_combo = ttk.Combobox(sidebar, textvariable=self.mode_var, state="readonly", 
                                       values=["Image (ResNet18)", "Text (CLIP)"])
        self.mode_combo.pack(padx=20, pady=5, fill="x")
        self.mode_combo.bind("<<ComboboxSelected>>", self.toggle_mode)

        tk.Label(sidebar, text="Distance Metric:", bg=COLORS["bg_dark"], fg="#bdc3c7").pack(pady=(10,0))
        self.metric_var = tk.StringVar(value="Cosine Similarity")
        self.metric_combo = ttk.Combobox(sidebar, textvariable=self.metric_var, state="readonly", 
                                         values=["Cosine Similarity", "Euclidean Distance"])
        self.metric_combo.pack(padx=20, pady=5, fill="x")
        
        self.input_frame = tk.Frame(sidebar, bg=COLORS["bg_dark"])
        self.input_frame.pack(fill="x", pady=20)
        
        self.status_lbl = tk.Label(sidebar, text="System Ready", bg=COLORS["bg_dark"], fg="#2ecc71")
        self.status_lbl.pack(side="bottom", pady=20)
        self.progress = ttk.Progressbar(sidebar, mode='indeterminate')
        
        # Main Area
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        
        self.tab_res = tk.Frame(self.notebook, bg=COLORS["bg_light"])
        self.notebook.add(self.tab_res, text=" Search Results ")
        self.tab_plot = tk.Frame(self.notebook)
        self.notebook.add(self.tab_plot, text=" Embedding Visualization ")
        
        self.canvas = tk.Canvas(self.tab_res, bg=COLORS["bg_light"], highlightthickness=0)
        self.scroll = ttk.Scrollbar(self.tab_res, orient="vertical", command=self.canvas.yview)
        self.res_frame = tk.Frame(self.canvas, bg=COLORS["bg_light"])
        self.res_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0,0), window=self.res_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scroll.set)
        
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scroll.pack(side="right", fill="y")
        
        self.toggle_mode()
        self.refresh_plot()

    # --- CRUD Actions ---
    def add_to_db_ui(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
        if not path: return
        
        self.status_lbl.config(text="Adding to DB...", fg="orange")
        self.progress.pack(side="bottom", fill="x", padx=20)
        self.progress.start()
        
        # Run in thread (for UI not getting freezed)
        threading.Thread(target=self._async_add_to_db, args=(path,)).start()
        
    def _async_add_to_db(self, path):
        try:
            self.db.add_image(path)
            self.root.after(0, self.reset_status)
            self.root.after(0, lambda: messagebox.showinfo("Success", "Image successfully added to the database!"))
            self.root.after(0, self.refresh_plot) # Refresh the scatter plot
        except Exception as e:
            self.root.after(0, self.reset_status)
            self.root.after(0, lambda: messagebox.showerror("Database Error", str(e)))

    def delete_from_db_ui(self, image_id):
        # Ask for confirmation
        confirm = messagebox.askyesno("Confirm Delete", f"Are you sure you want to permanently delete {image_id}?")
        if confirm:
            self.status_lbl.config(text="Deleting...", fg="orange")
            threading.Thread(target=self._async_delete, args=(image_id,)).start()

    def _async_delete(self, image_id):
        try:
            self.db.delete_image(image_id)
            self.root.after(0, self.reset_status)
            # Re-run the last search so the deleted image disappears from the UI
            if self.last_search_query:
                self.root.after(0, lambda: self.run_search(self.last_search_query, self.last_search_is_txt))
            else:
                self.root.after(0, self.refresh_plot)
        except Exception as e:
            self.root.after(0, self.reset_status)
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))

    # --- Standard UI Logic ---
    def toggle_mode(self, e=None):
        for w in self.input_frame.winfo_children(): w.destroy()
        
        if self.mode_var.get() == "Image (ResNet18)":
            self.search_mode = "resnet"
            self.lbl_prev = tk.Label(self.input_frame, text="[No Image Selected]", bg="#34495e", fg="white", height=8)
            self.lbl_prev.pack(pady=10, padx=20, fill="x")
            ttk.Button(self.input_frame, text="Upload & Search Image", command=self.upload_img).pack(padx=20, fill="x")
        else:
            self.search_mode = "clip"
            tk.Label(self.input_frame, text="Enter Search Query:", bg=COLORS["bg_dark"], fg="white").pack(anchor="w", padx=20)
            self.entry = tk.Entry(self.input_frame, font=("Helvetica", 12))
            self.entry.pack(padx=20, fill="x", pady=5)
            self.entry.bind("<Return>", lambda e: self.search_text())
            ttk.Button(self.input_frame, text="Search Text", command=self.search_text).pack(padx=20, pady=10, fill="x")
            
        self.refresh_plot()

    def upload_img(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
        if not path: return
        img = Image.open(path)
        img = ImageOps.contain(img, (200, 200))
        ph = ImageTk.PhotoImage(img)
        self.lbl_prev.config(image=ph, text="", height=0)
        self.lbl_prev.image = ph
        self.run_search(path, is_txt=False)

    def search_text(self):
        txt = self.entry.get().strip()
        if txt: self.run_search(txt, is_txt=True)

    def run_search(self, query, is_txt):
        self.last_search_query = query
        self.last_search_is_txt = is_txt
        
        self.status_lbl.config(text="Extracting Features...", fg="orange")
        self.progress.pack(side="bottom", fill="x", padx=20)
        self.progress.start()
        
        try:
            if is_txt: vec = self.ext_clip.get_text_embedding(query)
            else: vec = self.ext_res.get_embedding(query)
            
            if np.count_nonzero(vec) == 0:
                self.reset_status()
                messagebox.showerror("Math Error", "The AI generated an empty zero-vector.")
                return

            self.current_query_vec = vec
            self.status_lbl.config(text="Searching Database...")
            threading.Thread(target=self.process_search, args=(vec,)).start()
            
        except Exception as e:
            self.reset_status()
            self.status_lbl.config(text="Extraction Error", fg="red")
            messagebox.showerror("AI Crash", f"Extraction failed:\n\n{str(e)}")

    def process_search(self, vec):
        try:
            metric_choice = "euclidean" if "Euclidean" in self.metric_var.get() else "cosine"
            
            # Disable LSH for Text Search to prevent the "Modality Gap" drop in accuracy.
            enable_lsh = not self.last_search_is_txt 
            
            res, t = self.db.search(vec, mode=self.search_mode, metric=metric_choice, use_lsh=enable_lsh)
            self.root.after(0, lambda: self.show_res(res, t))
            
        except Exception as e:
            self.root.after(0, self.reset_status)
            self.root.after(0, lambda: messagebox.showerror("DB Error", str(e)))

    def show_res(self, res, t):
        self.reset_status()
        self.status_lbl.config(text=f"Done ({t:.3f}s)", fg="#2ecc71")
        
        for w in self.res_frame.winfo_children(): w.destroy()
        
        if not res:
            tk.Label(self.res_frame, text="No matches found in database.", font=("Helvetica", 14), bg=COLORS["bg_light"]).grid(row=0, column=0, pady=20, padx=20)
            return

        r, c = 0, 0
        for item in res:
            fr = tk.Frame(self.res_frame, bg="white", bd=1, relief="solid")
            fr.grid(row=r, column=c, padx=15, pady=15)
            
            try:
                im = Image.open(item['path'])
                im = ImageOps.fit(im, (160, 160))
                ph = ImageTk.PhotoImage(im)
                l = tk.Label(fr, image=ph, bg="white")
                l.image = ph
                l.pack(padx=5, pady=5)
            except: 
                tk.Label(fr, text="Image Error", width=20, height=10, bg="gray").pack(padx=5, pady=5)
            
            if item.get('metric', 'cosine') == "cosine": score_text = f"Match: {item['score']*100:.1f}%"
            else: score_text = f"Dist: {item['score']:.3f}"
                
            tk.Label(fr, text=score_text, bg="white", fg="#2980b9", font=("Helvetica", 10, "bold")).pack()
            tk.Label(fr, text=item['id'][:15], bg="white", fg="#7f8c8d", font=("Helvetica", 8)).pack(pady=(0,5))
            
            # CRUD: Add Delete Button
            btn_delete = ttk.Button(fr, text="Delete ❌", style="Del.TButton", 
                                   command=lambda img_id=item['id']: self.delete_from_db_ui(img_id))
            btn_delete.pack(pady=5, fill="x")
            
            c += 1
            if c > 2:
                c = 0
                r += 1
        
        self.refresh_plot()
        self.notebook.select(self.tab_res)

    def refresh_plot(self):
        for w in self.tab_plot.winfo_children(): w.destroy()
        vecs, labels = self.db.get_all_data(self.search_mode)
        if len(vecs) > 0:
            fig = create_advanced_plot(vecs, labels, self.current_query_vec)
            can = FigureCanvasTkAgg(fig, master=self.tab_plot)
            can.draw()
            NavigationToolbar2Tk(can, self.tab_plot).update()
            can.get_tk_widget().pack(fill="both", expand=True)
        else:
            tk.Label(self.tab_plot, text="Database is empty.").pack(pady=50)

    def reset_status(self):
        self.progress.stop()
        self.progress.pack_forget()

if __name__ == "__main__":
    root = tk.Tk()
    app = ModernCBIRApp(root)
    root.mainloop()