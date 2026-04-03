from fpdf import FPDF
pdf = FPDF()
pdf.add_page()
pdf.set_font('Helvetica', size=12)
with open('notes.txt', 'r') as f:
    for line in f:
        pdf.cell(200, 10, txt=line.strip(), ln=True)
pdf.output('notes.pdf')
print('Done: notes.pdf created')
