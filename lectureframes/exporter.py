"""PDF and archive export module using ReportLab and Pillow.

Assembles curated lecture slides into:
1. A note-taking PDF document featuring:
   - Clean title cover page with video title, link, and lecture metadata.
   - Landscape-friendly single-frame-per-page layouts:
     * 'notes-right': Screenshot on the left (~60%), lined note area on the right.
     * 'notes-below': Screenshot on top (~60%), lined note area below.
   - Clickable timestamp links under each slide that open YouTube at that exact time (?t=seconds).
   - Clean page numbering and document branding.
2. A ZIP archive containing all selected slide frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import textwrap
from typing import List, Literal, Optional, Sequence, Tuple
import zipfile

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfgen import canvas

from lectureframes.selector import SelectedFrame


@dataclass
class ExporterOptions:
    """Configuration options for PDF rendering and archiving.

    Attributes:
        layout: 'notes-right' (slide on left, lined area on right)
            or 'notes-below' (slide on top, lined area below).
        line_spacing: Distance in points between ruled note lines.
        images_only: If True, skips PDF generation and only creates image ZIP.
    """

    layout: Literal["notes-right", "notes-below"] = "notes-right"
    line_spacing: float = 22.0
    images_only: bool = False


def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS or MM:SS string for display.

    Args:
        seconds: Time in seconds.

    Returns:
        Formatted string (e.g. '02:35' or '01:14:20').
    """
    total_sec = max(0, int(round(seconds)))
    h = total_sec // 3600
    m = (total_sec % 3600) // 60
    s = total_sec % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def make_youtube_timestamp_url(base_url: str, seconds: float) -> str:
    """Construct a clean YouTube URL that starts playback at the specified second.

    Args:
        base_url: Original YouTube video URL.
        seconds: Target playback timestamp in seconds.

    Returns:
        URL with accurate '?t=...s' or '&t=...s' parameter.
    """
    sec_int = max(0, int(round(seconds)))
    # Strip any existing timestamp parameter
    clean_url = re.sub(r"([?&])t=\d+s?", "", base_url.strip())
    # Clean trailing query markers if any
    clean_url = clean_url.rstrip("?&")
    sep = "&" if "?" in clean_url else "?"
    return f"{clean_url}{sep}t={sec_int}s"


def create_frames_zip(
    frames: Sequence[SelectedFrame],
    output_zip_path: Path,
) -> Path:
    """Compress the selected slide frames into a standalone ZIP archive.

    Args:
        frames: Sequence of curated SelectedFrame instances.
        output_zip_path: Path where the .zip archive should be written.

    Returns:
        Path to the generated ZIP file.
    """
    output_zip_path = Path(output_zip_path)
    output_zip_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, sf in enumerate(frames, start=1):
            ts_label = format_timestamp(sf.timestamp).replace(":", "-")
            status_prefix = "partial_" if sf.status == "partial" else ""
            archive_filename = f"{idx:02d}_{status_prefix}slide_{ts_label}.jpg"
            zf.write(sf.file_path, arcname=archive_filename)

    return output_zip_path


class PDFExporter:
    """Renders curated lecture slides into a note-taking PDF document."""

    def __init__(self, options: Optional[ExporterOptions] = None) -> None:
        """Initialize exporter with options.

        Args:
            options: Layout and rendering settings.
        """
        self.options = options or ExporterOptions()

    def build_pdf(
        self,
        frames: Sequence[SelectedFrame],
        output_pdf_path: Path,
        video_title: str,
        video_url: str,
    ) -> Path:
        """Render the complete note-taking PDF document.

        Args:
            frames: Sequence of selected lecture frames.
            output_pdf_path: Destination path for the resulting PDF.
            video_title: Video title string for the cover page.
            video_url: Video URL for clickable hyperlinks.

        Returns:
            Path to the saved PDF file.
        """
        output_pdf_path = Path(output_pdf_path)
        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

        pagesize = landscape(A4)
        page_w, page_h = pagesize

        c = canvas.Canvas(str(output_pdf_path), pagesize=pagesize)
        total_pages = 1 + len(frames)  # 1 cover page + N slide pages

        # -----------------------------------------------------------------
        # 1. Title Cover Page
        # -----------------------------------------------------------------
        self._draw_cover_page(
            c=c,
            page_w=page_w,
            page_h=page_h,
            video_title=video_title,
            video_url=video_url,
            frames=frames,
        )
        c.showPage()

        # -----------------------------------------------------------------
        # 2. Slide Pages with Ruled Notes
        # -----------------------------------------------------------------
        for slide_idx, frame in enumerate(frames, start=1):
            current_page_num = slide_idx + 1

            if self.options.layout == "notes-below":
                self._draw_slide_page_notes_below(
                    c=c,
                    page_w=page_w,
                    page_h=page_h,
                    frame=frame,
                    slide_idx=slide_idx,
                    total_slides=len(frames),
                    page_num=current_page_num,
                    total_pages=total_pages,
                    video_url=video_url,
                )
            else:  # default 'notes-right'
                self._draw_slide_page_notes_right(
                    c=c,
                    page_w=page_w,
                    page_h=page_h,
                    frame=frame,
                    slide_idx=slide_idx,
                    total_slides=len(frames),
                    page_num=current_page_num,
                    total_pages=total_pages,
                    video_url=video_url,
                )
            c.showPage()

        c.save()
        return output_pdf_path

    # =====================================================================
    # Cover Page Drawing
    # =====================================================================

    def _draw_cover_page(
        self,
        c: canvas.Canvas,
        page_w: float,
        page_h: float,
        video_title: str,
        video_url: str,
        frames: Sequence[SelectedFrame],
    ) -> None:
        """Render a clean, modern title cover page."""
        margin = 54.0

        # Background decorative accent banner
        c.setFillColor(colors.HexColor("#0F172A"))  # Deep navy slate
        c.rect(0, page_h - 14, page_w, 14, fill=1, stroke=0)

        # Header Badge
        c.setFillColor(colors.HexColor("#2563EB"))  # Royal blue
        c.setFont("Helvetica-Bold", 11)
        c.drawString(margin, page_h - 70, "LECTUREFRAMES NOTEBOOK")

        # Title (wrapped nicely to prevent overflow)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont("Helvetica-Bold", 26)

        title_lines = textwrap.wrap(video_title, width=48)
        title_y = page_h - 115
        for line in title_lines[:3]:  # Cap at 3 lines
            c.drawString(margin, title_y, line)
            title_y -= 32

        # Video URL (Clickable Hyperlink)
        link_y = title_y - 10
        c.setFont("Helvetica-Bold", 10)
        c.setFillColor(colors.HexColor("#64748B"))
        c.drawString(margin, link_y, "SOURCE VIDEO:")

        url_display = video_url if len(video_url) < 80 else video_url[:77] + "..."
        c.setFont("Helvetica", 11)
        c.setFillColor(colors.HexColor("#2563EB"))
        c.drawString(margin + 90, link_y, url_display)

        # Add clickable link rectangle for the URL
        url_text_width = c.stringWidth(url_display, "Helvetica", 11)
        c.linkURL(video_url, (margin + 90, link_y - 2, margin + 90 + url_text_width, link_y + 12), relative=0)

        # Divider line
        div_y = link_y - 28
        c.setStrokeColor(colors.HexColor("#E2E8F0"))
        c.setLineWidth(1.0)
        c.line(margin, div_y, page_w - margin, div_y)

        # Metadata Card
        clean_count = sum(1 for f in frames if f.status == "clean")
        partial_count = len(frames) - clean_count

        card_y = div_y - 35
        c.setFillColor(colors.HexColor("#1E293B"))
        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin, card_y, "Lecture Summary")

        c.setFont("Helvetica", 10)
        c.setFillColor(colors.HexColor("#475569"))
        c.drawString(margin, card_y - 24, f"• Total Curated Slides : {len(frames)} slides ({clean_count} clean, {partial_count} partial)")
        c.drawString(margin, card_y - 42, f"• Layout Format        : {self.options.layout.replace('-', ' ').title()} (Handwriting Ruled)")
        c.drawString(margin, card_y - 60, f"• Generated Date       : {datetime.now().strftime('%B %d, %Y at %H:%M')}")
        c.drawString(margin, card_y - 78, "• Interactive Features : Each slide includes a direct, clickable video jump link")

        # Footer branding
        c.setFillColor(colors.HexColor("#94A3B8"))
        c.setFont("Helvetica", 9)
        c.drawString(margin, 36, "LectureFrames • 100% Local & Free Lecture Capture")
        c.drawRightString(page_w - margin, 36, "Cover Page")

    # =====================================================================
    # Layout 1: Notes on Right
    # =====================================================================

    def _draw_slide_page_notes_right(
        self,
        c: canvas.Canvas,
        page_w: float,
        page_h: float,
        frame: SelectedFrame,
        slide_idx: int,
        total_slides: int,
        page_num: int,
        total_pages: int,
        video_url: str,
    ) -> None:
        """Draw screenshot on left (~58% width), lined note-taking column on right."""
        margin = 32.0
        header_h = 30.0
        footer_h = 28.0

        content_y_bottom = margin + footer_h
        content_y_top = page_h - margin - header_h
        content_h = content_y_top - content_y_bottom
        content_w = page_w - 2 * margin

        # -----------------------------
        # Top Header
        # -----------------------------
        c.setFillColor(colors.HexColor("#64748B"))
        c.setFont("Helvetica-Bold", 9)
        c.drawString(margin, page_h - margin - 14, f"SLIDE {slide_idx} OF {total_slides}")

        if frame.status == "partial":
            c.setFillColor(colors.HexColor("#D97706"))  # Amber alert
            c.drawString(margin + 100, page_h - margin - 14, f"[PARTIAL VIEW - SPEAKER OCCLUSION: {frame.person_area_percent:.1f}%]")

        c.setStrokeColor(colors.HexColor("#E2E8F0"))
        c.setLineWidth(0.75)
        c.line(margin, page_h - margin - 20, page_w - margin, page_h - margin - 20)

        # -----------------------------
        # Left Column: Screenshot & Link
        # -----------------------------
        left_w = content_w * 0.58
        link_area_h = 26.0
        max_img_h = content_h - link_area_h

        # Compute aspect-preserving image dimensions
        with Image.open(frame.file_path) as im:
            orig_w, orig_h = im.size

        scale = min(left_w / orig_w, max_img_h / orig_h)
        disp_w = orig_w * scale
        disp_h = orig_h * scale

        img_x = margin + (left_w - disp_w) / 2
        img_y = content_y_top - disp_h

        # Draw frame image with clean crisp border
        c.drawImage(str(frame.file_path), img_x, img_y, width=disp_w, height=disp_h)
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.setLineWidth(0.75)
        c.rect(img_x, img_y, disp_w, disp_h, fill=0)

        # Clickable timestamp link below screenshot
        ts_str = format_timestamp(frame.timestamp)
        jump_url = make_youtube_timestamp_url(video_url, frame.timestamp)

        link_y = img_y - 18
        c.setFillColor(colors.HexColor("#2563EB"))  # Blue link
        c.setFont("Helvetica-Bold", 10)
        link_label = f"▶ {ts_str} • Jump to video"
        c.drawString(img_x, link_y, link_label)

        # Add clickable link rectangle
        label_w = c.stringWidth(link_label, "Helvetica-Bold", 10)
        c.linkURL(jump_url, (img_x, link_y - 2, img_x + label_w, link_y + 11), relative=0)

        # -----------------------------
        # Right Column: Lined Notes
        # -----------------------------
        notes_x = margin + left_w + 22.0
        notes_w = page_w - margin - notes_x

        c.setFillColor(colors.HexColor("#334155"))
        c.setFont("Helvetica-Bold", 11)
        c.drawString(notes_x, content_y_top - 12, "NOTES")

        # Ruled notebook lines
        c.setStrokeColor(colors.HexColor("#E2E8F0"))
        c.setLineWidth(0.65)
        line_y = content_y_top - 34.0
        while line_y > content_y_bottom + 10:
            c.line(notes_x, line_y, notes_x + notes_w, line_y)
            line_y -= self.options.line_spacing

        # -----------------------------
        # Footer & Page Numbers
        # -----------------------------
        c.setStrokeColor(colors.HexColor("#E2E8F0"))
        c.line(margin, margin + 18, page_w - margin, margin + 18)

        c.setFillColor(colors.HexColor("#94A3B8"))
        c.setFont("Helvetica", 9)
        c.drawString(margin, margin + 4, "LectureFrames")
        c.drawRightString(page_w - margin, margin + 4, f"Page {page_num} of {total_pages}")

    # =====================================================================
    # Layout 2: Notes Below
    # =====================================================================

    def _draw_slide_page_notes_below(
        self,
        c: canvas.Canvas,
        page_w: float,
        page_h: float,
        frame: SelectedFrame,
        slide_idx: int,
        total_slides: int,
        page_num: int,
        total_pages: int,
        video_url: str,
    ) -> None:
        """Draw screenshot on top (~55% height), lined note-taking area below."""
        margin = 32.0
        header_h = 26.0
        footer_h = 24.0

        content_y_bottom = margin + footer_h
        content_y_top = page_h - margin - header_h
        content_h = content_y_top - content_y_bottom
        content_w = page_w - 2 * margin

        # Top Header
        c.setFillColor(colors.HexColor("#64748B"))
        c.setFont("Helvetica-Bold", 9)
        c.drawString(margin, page_h - margin - 12, f"SLIDE {slide_idx} OF {total_slides}")

        if frame.status == "partial":
            c.setFillColor(colors.HexColor("#D97706"))
            c.drawString(margin + 100, page_h - margin - 12, f"[PARTIAL VIEW - SPEAKER OCCLUSION: {frame.person_area_percent:.1f}%]")

        c.setStrokeColor(colors.HexColor("#E2E8F0"))
        c.line(margin, page_h - margin - 18, page_w - margin, page_h - margin - 18)

        # Top Screenshot Section (takes ~55% height)
        max_img_w = content_w * 0.85
        max_img_h = content_h * 0.52

        with Image.open(frame.file_path) as im:
            orig_w, orig_h = im.size

        scale = min(max_img_w / orig_w, max_img_h / orig_h)
        disp_w = orig_w * scale
        disp_h = orig_h * scale

        img_x = margin + (content_w - disp_w) / 2
        img_y = content_y_top - disp_h

        c.drawImage(str(frame.file_path), img_x, img_y, width=disp_w, height=disp_h)
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.setLineWidth(0.75)
        c.rect(img_x, img_y, disp_w, disp_h, fill=0)

        # Clickable link below screenshot
        ts_str = format_timestamp(frame.timestamp)
        jump_url = make_youtube_timestamp_url(video_url, frame.timestamp)

        link_y = img_y - 16
        c.setFillColor(colors.HexColor("#2563EB"))
        c.setFont("Helvetica-Bold", 10)
        link_label = f"▶ {ts_str} • Jump to video"
        c.drawString(img_x, link_y, link_label)
        label_w = c.stringWidth(link_label, "Helvetica-Bold", 10)
        c.linkURL(jump_url, (img_x, link_y - 2, img_x + label_w, link_y + 11), relative=0)

        # Bottom Notes Section
        notes_top = link_y - 20
        c.setFillColor(colors.HexColor("#334155"))
        c.setFont("Helvetica-Bold", 10)
        c.drawString(margin, notes_top, "NOTES")

        # Ruled lines across full width
        c.setStrokeColor(colors.HexColor("#E2E8F0"))
        c.setLineWidth(0.65)
        line_y = notes_top - 18
        while line_y > content_y_bottom + 8:
            c.line(margin, line_y, page_w - margin, line_y)
            line_y -= self.options.line_spacing

        # Footer
        c.setStrokeColor(colors.HexColor("#E2E8F0"))
        c.line(margin, margin + 16, page_w - margin, margin + 16)

        c.setFillColor(colors.HexColor("#94A3B8"))
        c.setFont("Helvetica", 9)
        c.drawString(margin, margin + 3, "LectureFrames")
        c.drawRightString(page_w - margin, margin + 3, f"Page {page_num} of {total_pages}")
