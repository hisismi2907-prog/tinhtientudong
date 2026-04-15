import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from ultralytics import YOLO
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import time
import qrcode
import io
import unicodedata


def load_products_from_json(json_path: str = 'products.json'):
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        products = {}
        colors = {}
        
        for item in data.get('products', []):
            class_name = item['class_name']
            products[class_name] = {
                'name': item['name'],
                'price': item['price'],
                'description': item.get('description', '')
            }
            colors[class_name] = tuple(item['color'])
        
        return products, colors
    except FileNotFoundError:
        print(f"Không tìm thấy file {json_path}, sử dụng dữ liệu mặc định")
        return get_default_products()

def get_default_products():
    # Dữ liệu dự phòng dùng khi không tìm thấy products.json
    products = {
        'bottle': {'name': 'Chai nước', 'price': 15000, 'description': 'Chai nước uống'},
        'apple': {'name': 'Táo', 'price': 12000, 'description': 'Táo tươi'},
        'banana': {'name': 'Chuối', 'price': 10000, 'description': 'Chuối vàng'},
        'orange': {'name': 'Cam', 'price': 13000, 'description': 'Cam tươi'},
        'cup': {'name': 'Cốc', 'price': 20000, 'description': 'Cốc uống nước'},
    }
    colors = {
        'bottle': (0, 255, 0),
        'apple': (0, 165, 255),
        'banana': (0, 255, 255),
        'orange': (0, 140, 255),
        'cup': (255, 0, 0),
    }
    return products, colors

# Tải dữ liệu sản phẩm ban đầu
PRODUCTS, COLORS = load_products_from_json()


def parse_args():
    # Định nghĩa các tham số dòng lệnh khi chạy chương trình
    parser = argparse.ArgumentParser(description='Smart Retail - YOLOv8 object detection')
    parser.add_argument('--source', type=str, default='0', help='Nguồn ảnh/video: image path, video path, hoặc 0 cho webcam')
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='Đường dẫn weights YOLOv8')
    parser.add_argument('--conf', type=float, default=0.3, help='Ngưỡng confidence để lọc kết quả')
    parser.add_argument('--products', type=str, default='products.json', help='Đường dẫn file JSON chứa dữ liệu sản phẩm')
    return parser.parse_args()


def load_model(weights_path: str):
    # Khởi tạo model YOLO từ file weights
    model = YOLO(weights_path)
    return model


def remove_accents(text: str) -> str:
    # Loại bỏ dấu tiếng Việt, giữ lại ký tự ASCII cơ bản.
    normalized = unicodedata.normalize('NFKD', text)
    return ''.join(ch for ch in normalized if not unicodedata.combining(ch))


def format_label(name: str, conf: float, price: int):
    # Tạo chuỗi nhãn hiển thị tên sản phẩm, confidence và giá tiền.
    # Sử dụng tên không dấu để tránh lỗi font hiển thị.
    name = remove_accents(name)
    return f'{name} {conf:.2f} ({price}đ)'



def format_label(name: str, conf: float, price: int):
    # Tạo chuỗi nhãn hiển thị tên sản phẩm, confidence và giá tiền.
    # Ví dụ: "Tao 0.87 (12000đ)"
    return f'{name} {conf:.2f} ({price}đ)'


def detect_and_draw(model, frame: np.ndarray, conf_thresh: float):
    # Chạy YOLO trên frame và vẽ kết quả lên ảnh.
    # Giá trị return: frame đã vẽ, tổng giá tiền, danh sách sản phẩm đã nhận diện.
    results = model(frame, conf=conf_thresh)[0]
    total = 0
    products = []

    for r in results.boxes:
        cls_id = int(r.cls[0])
        conf = float(r.conf[0])
        cls_name = model.names.get(cls_id, str(cls_id))

        # Nếu lớp máy học trả về không tồn tại trong dữ liệu sản phẩm thì bỏ qua
        if cls_name not in PRODUCTS:
            continue

        item = PRODUCTS[cls_name]
        total += item['price']

        # Lưu thông tin đã nhận diện để cập nhật bảng sản phẩm
        products.append((item['name'], conf, item['price']))

        x1, y1, x2, y2 = map(int, r.xyxy[0].tolist())
        color = COLORS.get(cls_name, (255, 255, 255))
        label = format_label(item['name'], conf, item['price'])

        # Vẽ hộp bao quanh đối tượng và tên + confidence lên hình
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return frame, total, products




def open_source(source: str):
    # Với source là một số, dùng webcam tương ứng.
    if source.isdigit():
        return cv2.VideoCapture(int(source)), True
    # Với source là file ảnh, đọc ảnh bằng OpenCV.
    elif Path(source).suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
        img = cv2.imread(source)
        if img is None:
            raise FileNotFoundError(f'Không đọc được ảnh: {source}')
        return img, False
    # Với source không phải số và không phải ảnh, thử mở video hoặc stream.
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise FileNotFoundError(f'Không mở được video/webcam: {source}')
        return cap, True


class QRPaymentWindow:
    def __init__(self, total_amount):
        self.total_amount = total_amount
        self.payment_confirmed = False
        
        # Tạo cửa sổ mới để hiển thị mã QR và nút xác nhận
        self.qr_window = tk.Toplevel()
        self.qr_window.title('Thanh toán QR')
        self.qr_window.geometry('500x650')
        self.qr_window.configure(bg='white')
        
        # Tiêu đề
        title_label = ttk.Label(self.qr_window, text='QUÉT MÃ QR ĐỂ THANH TOÁN', font=('Arial', 14, 'bold'))
        title_label.pack(pady=20)
        
        # Hiển thị số tiền
        amount_label = ttk.Label(self.qr_window, text=f'Số tiền: {total_amount:,} VND', font=('Arial', 16, 'bold'), foreground='red')
        amount_label.pack(pady=10)
        
        # Tạo và hiển thị QR code
        self.create_qr_code()
        
        # Frame chứa hai nút
        button_frame = ttk.Frame(self.qr_window)
        button_frame.pack(pady=20)
        
        confirm_btn = ttk.Button(button_frame, text='✓ Đã quét và thanh toán', command=self.confirm_payment)
        confirm_btn.pack(side='left', padx=10)
        
        cancel_btn = ttk.Button(button_frame, text='✗ Hủy', command=self.cancel_payment)
        cancel_btn.pack(side='left', padx=10)
        
        # Ghi chú hướng dẫn
        note_label = ttk.Label(self.qr_window, text='Nhấn nút sau khi quét QR thành công', font=('Arial', 10))
        note_label.pack(pady=10)
        
        self.qr_window.protocol('WM_DELETE_WINDOW', self.cancel_payment)

    def create_qr_code(self):
        """Tạo mã QR từ số tiền và hiển thị lên cửa sổ Tkinter."""
        # Dữ liệu QR đơn giản: chuỗi mô tả thanh toán.
        qr_data = f"Thanh toan {self.total_amount} VND"
        
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=10,
            border=2,
        )
        qr.add_data(qr_data)
        qr.make(fit=True)
        
        # Tạo ảnh mã QR và chuyển thành đối tượng PhotoImage để Tkinter dùng được
        qr_image = qr.make_image(fill_color="black", back_color="white")
        qr_image = qr_image.resize((400, 400), Image.Resampling.LANCZOS)
        self.qr_photo = ImageTk.PhotoImage(qr_image)
        
        qr_label = tk.Label(self.qr_window, image=self.qr_photo, bg='white')
        qr_label.pack(pady=20)

    def confirm_payment(self):
        """Xác nhận người dùng đã quét mã và thanh toán thành công."""
        self.payment_confirmed = True
        messagebox.showinfo('Thành công', f'✓ Thanh toán {self.total_amount:,} VND thành công!')
        self.qr_window.destroy()

    def cancel_payment(self):
        """Đóng cửa sổ QR và đánh dấu không thanh toán."""
        self.payment_confirmed = False
        self.qr_window.destroy()


class VideoApp:
    def __init__(self, root, model, source_obj, is_video, conf_thresh):
        self.root = root
        self.model = model
        self.conf_thresh = conf_thresh
        self.source_obj = source_obj
        self.is_video = is_video
        self.video_image = None
        self.quantity_entries = {}  # Lưu trữ các entry cho số lượng
        self.detected_products = {}  # Lưu trữ sản phẩm đã nhận diện: {name: {'price': price, 'conf': conf, 'quantity': qty, 'last_detected': time, 'last_frame_count': count}}
        self.product_frames = {}  # Lưu trữ các frame widget cho mỗi sản phẩm
        self.detection_cooldown = 2  # Cooldown tính theo giây

        self.root.title('Máy tính tiền tự động')
        self.root.geometry('1200x840')
        self.root.configure(bg='#eef2f7')

        self.style = ttk.Style(self.root)
        self.style.theme_use('clam')
        self.style.configure('Header.TLabel', font=('Segoe UI', 18, 'bold'), background='#1f3864', foreground='white')
        self.style.configure('SubHeader.TLabel', font=('Segoe UI', 11), background='#1f3864', foreground='white')
        self.style.configure('Card.TFrame', background='white', relief='flat')
        self.style.configure('CardHeader.TLabel', font=('Segoe UI', 12, 'bold'), background='white')
        self.style.configure('StatLabel.TLabel', font=('Segoe UI', 12), background='white')
        self.style.configure('BigStat.TLabel', font=('Segoe UI', 16, 'bold'), background='white')
        self.style.configure('Accent.TButton', font=('Segoe UI', 11, 'bold'), background='#1f3864', foreground='white')

        self.count_var = tk.StringVar(value='0')
        self.total_var = tk.StringVar(value='0 VND')
        self.final_total_var = tk.StringVar(value='0 VND')

        main_frame = ttk.Frame(self.root, style='Card.TFrame', padding=16)
        main_frame.pack(fill='both', expand=True, padx=12, pady=12)

        header_bar = ttk.Frame(main_frame, style='Card.TFrame')
        header_bar.pack(fill='x', pady=(0, 10))
        ttk.Label(header_bar, text='Máy tính tiền tự động', style='Header.TLabel').pack(side='left', padx=10, pady=10)

        content_frame = ttk.Frame(main_frame, style='Card.TFrame')
        content_frame.pack(fill='both', expand=True)

        left_frame = ttk.Frame(content_frame, style='Card.TFrame')
        left_frame.pack(side='left', fill='both', expand=True)

        self.image_label = tk.Label(left_frame, bg='black', width=86, height=28)
        self.image_label.pack(fill='both', expand=True, padx=0, pady=0)

        video_info_frame = ttk.Frame(left_frame, style='Card.TFrame')
        video_info_frame.pack(fill='x', pady=10)
        ttk.Label(video_info_frame, text='Camera trực tiếp', style='CardHeader.TLabel').pack(anchor='w', pady=(0, 4))

        right_frame = ttk.Frame(content_frame, style='Card.TFrame', width=360)
        right_frame.pack(side='right', fill='y', padx=(12, 0))

        order_card = ttk.Frame(right_frame, style='Card.TFrame', padding=12)
        order_card.pack(fill='both', expand=True)
        ttk.Label(order_card, text='Đơn hàng hiện tại', style='CardHeader.TLabel').pack(anchor='w', pady=(0, 4))

        stats_frame = ttk.Frame(order_card, style='Card.TFrame')
        stats_frame.pack(fill='x', pady=8)

        ttk.Label(stats_frame, text='Tổng tiền ước tính:', style='StatLabel.TLabel').grid(row=0, column=0, sticky='w', pady=4)
        ttk.Label(stats_frame, textvariable=self.total_var, style='BigStat.TLabel').grid(row=0, column=1, sticky='e')
        ttk.Label(stats_frame, text='Tổng thanh toán:', style='StatLabel.TLabel').grid(row=1, column=0, sticky='w')
        ttk.Label(stats_frame, textvariable=self.final_total_var, style='BigStat.TLabel').grid(row=1, column=1, sticky='e')

        ttk.Separator(order_card, orient='horizontal').pack(fill='x', pady=10)

        self.order_label = ttk.Label(order_card, text='Sản phẩm đã nhận diện', style='CardHeader.TLabel')
        self.order_label.pack(anchor='w', pady=(0, 8))

        products_frame = ttk.Frame(order_card, style='Card.TFrame')
        products_frame.pack(fill='both', expand=True)

        self.canvas = tk.Canvas(products_frame, bg='#f8fafc', highlightthickness=0)
        scrollbar = ttk.Scrollbar(products_frame, orient='vertical', command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas, style='Card.TFrame')

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        control_frame = ttk.Frame(order_card, style='Card.TFrame')
        control_frame.pack(fill='x', pady=12)

        self.clear_button = ttk.Button(control_frame, text='Xóa tất cả', command=self.clear_all_products)
        self.clear_button.pack(side='left')

        self.calc_button = ttk.Button(control_frame, text='Thanh toán QR', command=self.calculate_total)
        self.calc_button.pack(side='right')

        self.root.bind('<Return>', lambda e: self.calculate_total())

        self.root.protocol('WM_DELETE_WINDOW', self.on_close)
        self.update_frame()

    def calculate_total(self):
        """Tính tổng tiền cần thanh toán và hiển thị cửa sổ QR cho người dùng."""
        total_payment = 0
        
        # Duyệt tất cả sản phẩm đã nhận diện và tính tổng theo quantity
        for product_name, product_data in self.detected_products.items():
            quantity = product_data['quantity']
            price = product_data['price']
            total_payment += price * quantity
        
        self.final_total_var.set(f'Tổng tiền thanh toán: {total_payment:,} VND')
        
        # Nếu chưa có sản phẩm nào thì báo cảnh báo và không mở QR
        if total_payment == 0:
            messagebox.showwarning('Cảnh báo', 'Vui lòng thêm sản phẩm trước khi thanh toán!')
            return
        
        # Mở cửa sổ thanh toán QR và chờ người dùng thao tác
        qr_window = QRPaymentWindow(total_payment)
        self.root.wait_window(qr_window.qr_window)
        
        # Nếu người dùng xác nhận đã thanh toán thì xóa toàn bộ đơn hàng
        if qr_window.payment_confirmed:
            self.clear_all_products()
            messagebox.showinfo('Hoàn tất', 'Đơn hàng đã thanh toán thành công! Cảm ơn bạn!')

    def update_frame(self):
        """Lấy frame mới từ webcam hoặc ảnh tĩnh, xử lý và hiển thị."""
        if self.is_video:
            # Nếu nguồn là video/webcam thì đọc frame mới liên tục
            ret, frame = self.source_obj.read()
            if not ret:
                self.on_close()
                return
        else:
            # Nếu nguồn là ảnh tĩnh thì chỉ sử dụng một lần
            frame = self.source_obj

        # Lật ảnh ngang để nhìn giống gương (cam selfie)
        frame = cv2.flip(frame, 1)
        
        output, total, products = detect_and_draw(self.model, frame, self.conf_thresh)
        self.show_frame(output, total, products)

        # Nếu đang dùng webcam/video, tiếp tục gọi lại sau 10ms
        if self.is_video:
            self.root.after(10, self.update_frame)

    def show_frame(self, frame, total, products):
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        image = image.resize((860, 480), Image.Resampling.LANCZOS)
        self.video_image = ImageTk.PhotoImage(image=image)
        self.image_label.configure(image=self.video_image)

        # Thêm sản phẩm mới vào danh sách persistent
        self.add_new_products(products)
        
        # Cập nhật thống kê
        self.update_stats()

    def add_new_products(self, current_products):
        """Cập nhật danh sách sản phẩm đã nhận diện dựa trên frame hiện tại."""
        current_time = time.time()
        current_counts = {}
        latest_info = {}

        # Đếm số lần mỗi sản phẩm xuất hiện trong frame hiện tại
        # và giữ lại thông tin confidence tốt nhất cho mỗi loại.
        for name, conf, price in current_products:
            current_counts[name] = current_counts.get(name, 0) + 1
            if name not in latest_info or conf > latest_info[name]['conf']:
                latest_info[name] = {'conf': conf, 'price': price}

        for name, count in current_counts.items():
            info = latest_info[name]
            price = info['price']
            conf = info['conf']

            if name not in self.detected_products:
                # Nếu là sản phẩm mới, thêm vào dict và tạo widget hiển thị.
                self.detected_products[name] = {
                    'price': price,
                    'conf': conf,
                    'quantity': count,
                    'last_detected': current_time,
                    'last_frame_count': count
                }
                self.create_product_widget(name, price, conf)
            else:
                # Nếu đã có trong danh sách, chỉ tăng quantity khi số lượng mới lớn hơn trước
                last_time = self.detected_products[name]['last_detected']
                last_count = self.detected_products[name].get('last_frame_count', 0)
                if count > last_count:
                    time_diff = current_time - last_time
                    if time_diff >= self.detection_cooldown:
                        delta = count - last_count
                        self.detected_products[name]['quantity'] += delta
                        self.detected_products[name]['last_detected'] = current_time
                        if name in self.quantity_entries:
                            self.quantity_entries[name].set(str(self.detected_products[name]['quantity']))
                # Cập nhật số lượng xuất hiện ở frame hiện tại
                self.detected_products[name]['last_frame_count'] = count

        # Nếu sản phẩm không còn xuất hiện nữa, đặt last_frame_count về 0
        for name in list(self.detected_products.keys()):
            if name not in current_counts:
                self.detected_products[name]['last_frame_count'] = 0

    def update_stats(self):
        """Cập nhật thống kê tổng quát"""
        total_count = sum(product['quantity'] for product in self.detected_products.values())
        total_estimated = sum(product['price'] * product['quantity'] for product in self.detected_products.values())
        
        self.count_var.set(f'Tổng số lượng sản phẩm: {total_count}')
        self.total_var.set(f'Tổng tiền ước tính: {total_estimated:,} VND')

    def create_product_widget(self, name, price, conf):
        """Tạo một dòng giao diện hiển thị sản phẩm đã nhận diện."""
        product_frame = ttk.Frame(self.scrollable_frame)
        product_frame.pack(fill='x', pady=2)
        
        # Lưu trữ frame để có thể xóa widget này khi người dùng remove
        self.product_frames[name] = product_frame
        
        # Hiển thị tên sản phẩm không dấu để tránh lỗi font hiển thị
        display_name = remove_accents(name)
        ttk.Label(product_frame, text=display_name, width=20).grid(row=0, column=0, padx=5, sticky='w')
        
        # Hiển thị giá từng đơn vị
        ttk.Label(product_frame, text=f'{price:,}', width=12).grid(row=0, column=1, padx=5)
        
        # Hiển thị độ tin cậy detection
        ttk.Label(product_frame, text=f'{conf:.2f}', width=12).grid(row=0, column=2, padx=5)
        
        # Cho phép người dùng thay đổi số lượng nếu cần
        qty_var = tk.StringVar(value=str(self.detected_products[name]['quantity']))
        qty_entry = ttk.Entry(product_frame, textvariable=qty_var, width=8, justify='center')
        qty_entry.grid(row=0, column=3, padx=5)
        
        # Lưu biến để đọc/ghi quantity sau này
        self.quantity_entries[name] = qty_var
        
        # Kết nối event khi số lượng thay đổi
        qty_var.trace_add('write', lambda *args, var=qty_var, prod_name=name: self.on_quantity_change(prod_name, var))
        
        # Nút xóa sản phẩm khỏi đơn hàng
        remove_btn = ttk.Button(product_frame, text='Xóa', width=6, 
                               command=lambda n=name: self.remove_product(n))
        remove_btn.grid(row=0, column=4, padx=5)

    def on_quantity_change(self, product_name, qty_var):
        """Cập nhật giá trị quantity khi người dùng nhập số mới."""
        try:
            new_qty = int(qty_var.get())
            if new_qty > 0:
                # Cập nhật dữ liệu sản phẩm và refresh tổng tiền
                self.detected_products[product_name]['quantity'] = new_qty
                self.update_stats()
        except ValueError:
            # Nếu nhập không phải số, giữ nguyên giá trị cũ
            pass

    def remove_product(self, product_name):
        """Xóa sản phẩm khỏi dữ liệu và xóa widget tương ứng."""
        if product_name in self.detected_products:
            del self.detected_products[product_name]
        
        if product_name in self.quantity_entries:
            del self.quantity_entries[product_name]
            
        if product_name in self.product_frames:
            self.product_frames[product_name].destroy()
            del self.product_frames[product_name]
        
        # Cập nhật lại số lượng và tổng tiền sau khi xóa
        self.update_stats()

    def clear_all_products(self):
        """Xóa toàn bộ sản phẩm trong đơn hàng và reset giao diện."""
        # Xóa dữ liệu sản phẩm trong bộ nhớ
        self.detected_products.clear()
        self.quantity_entries.clear()
        
        # Huỷ tất cả widget hiển thị sản phẩm
        for frame in self.product_frames.values():
            frame.destroy()
        self.product_frames.clear()
        
        # Reset lại số liệu hiển thị
        self.update_stats()
        self.final_total_var.set('Tổng tiền thanh toán: 0 VND')

    def on_close(self):
        # Giải phóng camera nếu ứng dụng đang dùng video/webcam
        if self.is_video and hasattr(self.source_obj, 'release'):
            self.source_obj.release()
        self.root.quit()
        self.root.destroy()


def main():
    args = parse_args()
    
    # Tải dữ liệu sản phẩm từ file JSON theo tham số
    global PRODUCTS, COLORS
    PRODUCTS, COLORS = load_products_from_json(args.products)
    
    model = load_model(args.weights)
    source = args.source

    source_obj, is_video = open_source(source)

    root = tk.Tk()
    app = VideoApp(root, model, source_obj, is_video, args.conf)
    root.mainloop()


if __name__ == '__main__':
    main()
