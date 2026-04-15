#!/usr/bin/env python3
"""
Convert markdown document to PDF using available libraries.
Tries multiple approaches, falling back gracefully.
"""

import sys
from pathlib import Path


def try_markdown2pdf():
    """Try using markdown2pdf library."""
    try:
        import markdown2pdf
        md_file = Path("PROJECT_TECH_STACK_AND_BUDGET.md")
        pdf_file = Path("PROJECT_TECH_STACK_AND_BUDGET.pdf")
        markdown2pdf.convert(str(md_file), str(pdf_file))
        return pdf_file
    except ImportError:
        return None
    except Exception as e:
        print(f"markdown2pdf failed: {e}")
        return None


def try_weasyprint():
    """Try using weasyprint library."""
    try:
        from weasyprint import HTML, CSS
        from pathlib import Path

        md_file = Path("PROJECT_TECH_STACK_AND_BUDGET.md")
        pdf_file = Path("PROJECT_TECH_STACK_AND_BUDGET.pdf")
        
        # Read markdown and convert to simple HTML
        md_content = md_file.read_text(encoding="utf-8")
        
        # Simple markdown to HTML conversion
        html_content = markdown_to_html(md_content)
        
        # Convert HTML to PDF
        HTML(string=html_content).write_pdf(str(pdf_file))
        return pdf_file
    except ImportError:
        return None
    except Exception as e:
        print(f"weasyprint failed: {e}")
        return None


def try_reportlab():
    """Try using reportlab library."""
    try:
        from reportlab.lib.pagesizes import letter, A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
        from reportlab.lib import colors
        from pathlib import Path

        md_file = Path("PROJECT_TECH_STACK_AND_BUDGET.md")
        pdf_file = Path("PROJECT_TECH_STACK_AND_BUDGET.pdf")
        
        md_content = md_file.read_text(encoding="utf-8")
        
        # Create PDF
        doc = SimpleDocTemplate(str(pdf_file), pagesize=letter)
        story = []
        
        # Basic styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=20,
            textColor=colors.HexColor('#1f4788'),
            spaceAfter=12,
        )
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#2e5c8a'),
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            'CustomBody',
            parent=styles['BodyText'],
            fontSize=10,
            spaceAfter=6,
        )
        
        lines = md_content.split('\n')
        for line in lines:
            stripped = line.strip()
            
            if not stripped:
                story.append(Spacer(1, 0.1*inch))
            elif stripped.startswith('# '):
                title = stripped[2:].strip()
                story.append(Paragraph(title, title_style))
                story.append(Spacer(1, 0.1*inch))
            elif stripped.startswith('## '):
                heading = stripped[3:].strip()
                story.append(Paragraph(heading, heading_style))
                story.append(Spacer(1, 0.05*inch))
            elif stripped.startswith('### '):
                subheading = stripped[4:].strip()
                story.append(Paragraph(f"<b>{subheading}</b>", heading_style))
                story.append(Spacer(1, 0.05*inch))
            elif stripped.startswith('- '):
                bullet = stripped[2:].strip()
                story.append(Paragraph(f"• {bullet}", body_style))
            else:
                story.append(Paragraph(stripped, body_style))
        
        doc.build(story)
        return pdf_file
    except ImportError:
        return None
    except Exception as e:
        print(f"reportlab failed: {e}")
        return None


def markdown_to_html(md_content):
    """Simple markdown to HTML conversion."""
    lines = md_content.split('\n')
    html_lines = ['<html><head><meta charset="utf-8"><style>']
    html_lines.append('body { font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }')
    html_lines.append('h1 { color: #1f4788; border-bottom: 2px solid #2e5c8a; padding-bottom: 5px; }')
    html_lines.append('h2 { color: #2e5c8a; margin-top: 15px; }')
    html_lines.append('h3 { color: #4a7ba7; }')
    html_lines.append('code { background-color: #f4f4f4; padding: 2px 5px; border-radius: 3px; font-family: monospace; }')
    html_lines.append('pre { background-color: #f4f4f4; padding: 10px; border-radius: 5px; overflow-x: auto; }')
    html_lines.append('table { border-collapse: collapse; width: 100%; margin: 10px 0; }')
    html_lines.append('table, th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }')
    html_lines.append('th { background-color: #2e5c8a; color: white; }')
    html_lines.append('</style></head><body>')
    
    in_code = False
    in_table = False
    
    for line in lines:
        if line.startswith('```'):
            if in_code:
                html_lines.append('</pre>')
                in_code = False
            else:
                html_lines.append('<pre>')
                in_code = True
        elif in_code:
            html_lines.append(line + '\n')
        elif line.startswith('# '):
            html_lines.append(f'<h1>{line[2:].strip()}</h1>')
        elif line.startswith('## '):
            html_lines.append(f'<h2>{line[3:].strip()}</h2>')
        elif line.startswith('### '):
            html_lines.append(f'<h3>{line[4:].strip()}</h3>')
        elif line.startswith('| '):
            if not in_table:
                html_lines.append('<table>')
                in_table = True
            cells = [cell.strip() for cell in line.split('|')[1:-1]]
            if '-' in cells[0]:
                html_lines.append('<tr>')
                for cell in cells:
                    html_lines.append(f'<th>{cell}</th>')
                html_lines.append('</tr>')
            else:
                html_lines.append('<tr>')
                for cell in cells:
                    html_lines.append(f'<td>{cell}</td>')
                html_lines.append('</tr>')
        elif line.startswith('- ') and not line.startswith('- -'):
            html_lines.append(f'<li>{line[2:].strip()}</li>')
        elif line.strip() == '' and in_table:
            html_lines.append('</table>')
            in_table = False
        elif line.strip():
            html_lines.append(f'<p>{line}</p>')
    
    if in_table:
        html_lines.append('</table>')
    if in_code:
        html_lines.append('</pre>')
    
    html_lines.append('</body></html>')
    return '\n'.join(html_lines)


def main():
    """Convert markdown to PDF using available methods."""
    pdf_path = None
    
    # Try methods in order of preference
    methods = [
        ("reportlab", try_reportlab),
        ("weasyprint", try_weasyprint),
        ("markdown2pdf", try_markdown2pdf),
    ]
    
    for method_name, method_func in methods:
        print(f"Trying {method_name}...")
        pdf_path = method_func()
        if pdf_path:
            print(f"✓ Successfully created PDF using {method_name}")
            print(f"  Output: {pdf_path.absolute()}")
            return 0
    
    print("\n✗ No PDF conversion method available.")
    print("Please install one of: reportlab, weasyprint, or markdown2pdf")
    print("  pip install reportlab")
    print("  pip install weasyprint")
    print("  pip install markdown2pdf")
    return 1


if __name__ == "__main__":
    sys.exit(main())
