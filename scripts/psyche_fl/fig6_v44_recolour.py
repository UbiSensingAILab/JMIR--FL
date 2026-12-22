"""Figure 6 of v44: the figure of paired differences exactly as embedded in the v43 manuscript, with its plot marks
(intervals, markers, zero line, legend markers) changed from black to the blue of the other result figures. Only the
colour of existing pixels changes; no value is recomputed.   python fig6_v44_recolour.py SOURCE.docx OUT.png
"""
import io, sys, zipfile
import numpy as np
from PIL import Image
im = Image.open(io.BytesIO(zipfile.ZipFile(sys.argv[1]).read("word/media/image4.png"))).convert("RGB"); assert im.size == (2880, 1800); a = np.asarray(im).astype(float); blue = np.array([0x1f, 0x77, 0xa8], float)
# the plot area, without the 3 bands where a section heading runs into it (there only the zero line is recoloured), and the 2 legend markers
for x0, x1, y0, y1 in ((1150, 2320, 175, 660), (1800, 2320, 100, 175), (1800, 2320, 660, 760), (1150, 2320, 760, 955), (1800, 2320, 955, 1050), (1150, 2320, 1050, 1482), (480, 590, 1716, 1784), (1400, 1510, 1716, 1784)):
    r = a[y0:y1, x0:x1]; alpha = 1 - r.mean(2, keepdims=True) / 255; a[y0:y1, x0:x1] = 255 * (1 - alpha) + blue * alpha
Image.fromarray(a.round().astype("uint8")).save(sys.argv[2], dpi=(300, 300)); print(sys.argv[2])
