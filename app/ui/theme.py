"""Modern Windows 11-inspired Dark and Light QSS themes for ArchiveScanPro."""

DARK_QSS = """
* {
    font-family: "Segoe UI", "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
    color: #E8ECF2;
}

QMainWindow, QWidget#rootWidget {
    background-color: #16181D;
}

QWidget#topBar {
    background-color: #1E2128;
    border-bottom: 1px solid #2C313C;
}

QWidget#statusBarPanel {
    background-color: #1B1E24;
    border-top: 1px solid #2C313C;
}

QWidget#leftPanel, QWidget#rightPanel {
    background-color: #1B1E24;
    border: 1px solid #2A2F3A;
    border-radius: 10px;
}

QGroupBox {
    background-color: #20242C;
    border: 1px solid #2E3440;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: #9FB4D6;
    font-size: 12px;
}

QLabel {
    color: #DCE2EC;
    background: transparent;
}

QLabel#appTitle {
    font-size: 15px;
    font-weight: 700;
    color: #F4F7FC;
}

QLabel#sectionHint {
    font-size: 11px;
    color: #8E99AB;
}

QLabel#enginePillOk {
    background-color: #163327;
    color: #5CE0A0;
    border: 1px solid #255740;
    border-radius: 11px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#enginePillFallback {
    background-color: #1B2C42;
    color: #7DB8FF;
    border: 1px solid #2E4B70;
    border-radius: 11px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}

QFrame#reviewBanner {
    background-color: #3A2A12;
    border: 1px solid #8A5E1B;
    border-radius: 8px;
}

QLabel#reviewBannerText {
    color: #FFD98A;
    font-weight: 600;
}

QPushButton {
    background-color: #272B35;
    border: 1px solid #3A404E;
    border-radius: 7px;
    padding: 6px 12px;
    color: #E8ECF2;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #313744;
    border-color: #4B5366;
}

QPushButton:pressed {
    background-color: #22262F;
}

QPushButton:disabled {
    background-color: #1E2128;
    color: #5E6573;
    border-color: #2A2E38;
}

QPushButton#primaryBtn {
    background-color: #2B6FE8;
    border: 1px solid #3E82F7;
    color: #FFFFFF;
    font-weight: 600;
    padding: 7px 14px;
}

QPushButton#primaryBtn:hover {
    background-color: #3B7DF0;
}

QPushButton#primaryBtn:disabled {
    background-color: #223557;
    color: #7D95BD;
    border-color: #2B426B;
}

QPushButton#successBtn {
    background-color: #1E8A57;
    border: 1px solid #27A66A;
    color: #FFFFFF;
    font-weight: 600;
    padding: 8px 14px;
}

QPushButton#successBtn:hover {
    background-color: #259F65;
}

QPushButton#warningBtn {
    background-color: #B57419;
    border: 1px solid #D48E28;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton#warningBtn:hover {
    background-color: #CC8522;
}

QPushButton#dangerBtn {
    background-color: #9E2E39;
    border: 1px solid #BF3B48;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton#dangerBtn:hover {
    background-color: #B83643;
}

QPushButton#tabBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
    color: #9CA6B8;
}

QPushButton#tabBtn:checked {
    background-color: #2A3548;
    border-color: #3F5B88;
    color: #E8F0FF;
    font-weight: 600;
}

QPushButton#tabBtn:hover {
    background-color: #252A34;
    color: #DCE4F2;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #14171C;
    border: 1px solid #353B47;
    border-radius: 6px;
    padding: 5px 8px;
    color: #E8ECF2;
    selection-background-color: #2B6FE8;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #3E82F7;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #20242C;
    border: 1px solid #3A404E;
    selection-background-color: #2B6FE8;
    color: #E8ECF2;
}

QListWidget {
    background-color: #14171C;
    border: 1px solid #2A2F3A;
    border-radius: 8px;
    outline: 0;
    padding: 2px;
}

QListWidget::item {
    border-radius: 6px;
    padding: 6px 8px;
    margin: 1px 2px;
    color: #DCE2EC;
}

QListWidget::item:hover {
    background-color: #232833;
}

QListWidget::item:selected {
    background-color: #263E66;
    color: #FFFFFF;
}

QProgressBar {
    background-color: #14171C;
    border: 1px solid #2E3440;
    border-radius: 6px;
    height: 14px;
    text-align: center;
    font-size: 11px;
    color: #DCE2EC;
}

QProgressBar::chunk {
    background-color: #2B6FE8;
    border-radius: 5px;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #2C313C;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #4C8DFF;
    border: 2px solid #E8F0FF;
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
}

QSlider::sub-page:horizontal {
    background: #2B6FE8;
    border-radius: 3px;
}

QCheckBox {
    spacing: 8px;
    color: #DCE2EC;
}

QScrollArea {
    border: none;
    background: transparent;
}

QScrollArea > QWidget > QWidget {
    background: transparent;
}

QScrollBar:vertical {
    background: transparent;
    width: 9px;
    margin: 2px;
}

QScrollBar::handle:vertical {
    background: #363C49;
    border-radius: 4px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover {
    background: #4A5365;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QSplitter::handle {
    background: #16181D;
    width: 6px;
}

QMenu {
    background-color: #20242C;
    border: 1px solid #3A404E;
    border-radius: 6px;
    padding: 4px;
}

QMenu::item {
    padding: 6px 18px;
    border-radius: 4px;
}

QMenu::item:selected {
    background-color: #2B6FE8;
    color: #FFFFFF;
}

QDialog, QMessageBox, QFileDialog {
    background-color: #1E2128;
    color: #F1F5F9;
}

QMessageBox QLabel, QDialog QLabel {
    color: #F1F5F9;
    background: transparent;
}

QMessageBox QPushButton {
    min-width: 88px;
    padding: 6px 14px;
    background-color: #2B313D;
    color: #F1F5F9;
    border: 1px solid #454E61;
    border-radius: 6px;
}

QMessageBox QPushButton:hover {
    background-color: #363E4D;
}

QMessageBox QPushButton:default {
    background-color: #2B6FE8;
    border-color: #3E82F7;
    color: #FFFFFF;
}

QToolTip {
    background-color: #252A34;
    color: #F1F5F9;
    border: 1px solid #41495A;
    padding: 4px 8px;
    border-radius: 4px;
}

QPushButton#collapseBtn {
    background-color: #20242C;
    border: 1px solid #2E3440;
    border-radius: 7px;
    padding: 7px 10px;
    text-align: left;
    font-weight: 600;
    color: #9FB4D6;
}

QPushButton#collapseBtn:hover {
    background-color: #262B35;
    color: #DCE7FA;
}
"""

LIGHT_QSS = """
* {
    font-family: "Segoe UI", "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
    color: #1F2430;
}

QMainWindow, QWidget#rootWidget {
    background-color: #F2F4F8;
}

QWidget#topBar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #DCE1EA;
}

QWidget#statusBarPanel {
    background-color: #FFFFFF;
    border-top: 1px solid #DCE1EA;
}

QWidget#leftPanel, QWidget#rightPanel {
    background-color: #FFFFFF;
    border: 1px solid #DCE1EA;
    border-radius: 10px;
}

QGroupBox {
    background-color: #F7F9FC;
    border: 1px solid #DFE5EE;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: #36527E;
    font-size: 12px;
}

QLabel {
    color: #1F2430;
    background: transparent;
}

QLabel#appTitle {
    font-size: 15px;
    font-weight: 700;
    color: #131926;
}

QLabel#sectionHint {
    font-size: 11px;
    color: #667085;
}

QLabel#enginePillOk {
    background-color: #E7F6EE;
    color: #176B45;
    border: 1px solid #A7DEC0;
    border-radius: 11px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#enginePillFallback {
    background-color: #E8F1FE;
    color: #1E54A3;
    border: 1px solid #B6D1FA;
    border-radius: 11px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}

QFrame#reviewBanner {
    background-color: #FFF4E0;
    border: 1px solid #E5B567;
    border-radius: 8px;
}

QLabel#reviewBannerText {
    color: #7A4B08;
    font-weight: 600;
}

QPushButton {
    background-color: #F4F6FA;
    border: 1px solid #CFD6E2;
    border-radius: 7px;
    padding: 6px 12px;
    color: #1F2430;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #E9EEF6;
    border-color: #BAC4D6;
}

QPushButton:pressed {
    background-color: #DDE4F0;
}

QPushButton:disabled {
    background-color: #F2F4F8;
    color: #9AA3B2;
    border-color: #E2E6EE;
}

QPushButton#primaryBtn {
    background-color: #2563EB;
    border: 1px solid #1D4ED8;
    color: #FFFFFF;
    font-weight: 600;
    padding: 7px 14px;
}

QPushButton#primaryBtn:hover {
    background-color: #1D4ED8;
}

QPushButton#primaryBtn:disabled {
    background-color: #B4C9F5;
    border-color: #A5BEF2;
    color: #FFFFFF;
}

QPushButton#successBtn {
    background-color: #15803D;
    border: 1px solid #166534;
    color: #FFFFFF;
    font-weight: 600;
    padding: 8px 14px;
}

QPushButton#successBtn:hover {
    background-color: #166534;
}

QPushButton#warningBtn {
    background-color: #D97706;
    border: 1px solid #B45309;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton#dangerBtn {
    background-color: #DC2626;
    border: 1px solid #B91C1C;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton#tabBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
    color: #5C6678;
}

QPushButton#tabBtn:checked {
    background-color: #E7F0FF;
    border-color: #A6C3FA;
    color: #1A4DA8;
    font-weight: 600;
}

QPushButton#tabBtn:hover {
    background-color: #EEF2F8;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    border: 1px solid #CFD6E2;
    border-radius: 6px;
    padding: 5px 8px;
    color: #1F2430;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #2563EB;
}

QListWidget {
    background-color: #F7F9FC;
    border: 1px solid #DCE1EA;
    border-radius: 8px;
    outline: 0;
    padding: 2px;
}

QListWidget::item {
    border-radius: 6px;
    padding: 6px 8px;
    margin: 1px 2px;
    color: #1F2430;
}

QListWidget::item:hover {
    background-color: #E9EEF6;
}

QListWidget::item:selected {
    background-color: #DBEAFE;
    color: #143A85;
}

QProgressBar {
    background-color: #E9EEF6;
    border: 1px solid #CFD6E2;
    border-radius: 6px;
    height: 14px;
    text-align: center;
    font-size: 11px;
    color: #1F2430;
}

QProgressBar::chunk {
    background-color: #2563EB;
    border-radius: 5px;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #D5DCE8;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #2563EB;
    border: 2px solid #FFFFFF;
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
}

QSlider::sub-page:horizontal {
    background: #2563EB;
    border-radius: 3px;
}

QScrollArea {
    border: none;
    background: transparent;
}

QScrollArea > QWidget > QWidget {
    background: transparent;
}

QSplitter::handle {
    background: #F2F4F8;
    width: 6px;
}

QMenu {
    background-color: #FFFFFF;
    color: #111827;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 4px;
}

QMenu::item {
    padding: 6px 18px;
    border-radius: 4px;
    color: #111827;
}

QMenu::item:selected {
    background-color: #2563EB;
    color: #FFFFFF;
}

QDialog, QMessageBox, QFileDialog {
    background-color: #FFFFFF;
    color: #111827;
}

QMessageBox QLabel, QDialog QLabel {
    color: #111827;
    background: transparent;
}

QMessageBox QPushButton {
    min-width: 88px;
    padding: 6px 14px;
    background-color: #F3F4F6;
    color: #111827;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
}

QMessageBox QPushButton:hover {
    background-color: #E5E7EB;
}

QMessageBox QPushButton:default {
    background-color: #2563EB;
    border-color: #1D4ED8;
    color: #FFFFFF;
}

QToolTip {
    background-color: #FFFFFF;
    color: #111827;
    border: 1px solid #CBD5E1;
    padding: 4px 8px;
    border-radius: 4px;
}

QPushButton#collapseBtn {
    background-color: #F7F9FC;
    border: 1px solid #DFE5EE;
    border-radius: 7px;
    padding: 7px 10px;
    text-align: left;
    font-weight: 600;
    color: #36527E;
}

QPushButton#collapseBtn:hover {
    background-color: #ECF1F8;
    color: #1D4ED8;
}
"""


def get_stylesheet(theme: str) -> str:
    return LIGHT_QSS if theme == "light" else DARK_QSS
