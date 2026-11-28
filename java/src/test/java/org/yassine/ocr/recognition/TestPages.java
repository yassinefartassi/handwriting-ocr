package org.yassine.ocr.recognition;

import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/** Fake phone photos of a page, built from the reference lines in samples/ (shared by the tests). */
final class TestPages {

    static final int LINE_HEIGHT = 100;

    private TestPages() {}

    static BufferedImage line(String file) throws IOException {
        BufferedImage src = ImageIO.read(new File("../samples/" + file));
        int w = src.getWidth() * LINE_HEIGHT / src.getHeight();
        BufferedImage scaled = new BufferedImage(w, LINE_HEIGHT, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = scaled.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(src, 0, 0, w, LINE_HEIGHT, null);
        g.dispose();
        for (int y = 0; y < LINE_HEIGHT; y++) {               // IAM crops carry a light-gray background strip
            for (int x = 0; x < w; x++) {
                if ((scaled.getRGB(x, y) & 0xFF) > 215) scaled.setRGB(x, y, 0xFFFFFF);
            }
        }
        return scaled;
    }

    /** Lines stacked with `gap` pixels between them, the whole page tilted by `degrees`, light fading to the right. */
    static BufferedImage page(List<String> files, int gap, double degrees) throws IOException {
        return page(files, gap, degrees, false);
    }

    /** The same on notebook paper: gray ruling under every line (and on the empty rows), and a margin line. */
    static BufferedImage page(List<String> files, int gap, double degrees, boolean ruled) throws IOException {
        List<BufferedImage> lines = new ArrayList<>();
        for (String f : files) lines.add(line(f));
        int w = lines.stream().mapToInt(BufferedImage::getWidth).max().orElse(0) + 450;
        int h = 520 + lines.size() * (LINE_HEIGHT + gap);

        BufferedImage flat = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = flat.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, w, h);
        if (ruled) {
            g.setColor(new Color(120, 125, 145));
            // thin, slightly broken, stopping short of the edges: like real ruling seen through a phone camera
            g.setStroke(new java.awt.BasicStroke(2, java.awt.BasicStroke.CAP_BUTT, java.awt.BasicStroke.JOIN_MITER,
                    10, new float[]{90, 3}, 0));
            for (int ry = 260 + LINE_HEIGHT * 4 / 5 - 2 * (LINE_HEIGHT + gap); ry < h; ry += LINE_HEIGHT + gap) {
                g.drawLine(40, ry, w - 40, ry);               // ruling runs under the writing, touching it
            }
            g.setColor(new Color(200, 120, 120));
            g.drawLine(120, 40, 120, h - 40);                 // red margin
        }
        int y = 260;
        for (BufferedImage line : lines) {
            BufferedImage ink = ruled ? transparentPaper(line) : line;
            g.drawImage(ink, 180, y, null);
            y += LINE_HEIGHT + gap;
        }
        g.dispose();

        BufferedImage photo = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        g = photo.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, w, h);
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.rotate(Math.toRadians(degrees), w / 2.0, h / 2.0);
        g.drawImage(flat, 0, 0, null);
        g.dispose();

        for (int py = 0; py < h; py++) {                      // yellowish paper, darker towards the right
            for (int px = 0; px < w; px++) {
                double light = 1 - 0.45 * px / w;
                int v = photo.getRGB(px, py) & 0xFF;
                int r = (int) (v * 0.93 * light), gr = (int) (v * 0.90 * light), b = (int) (v * 0.80 * light);
                photo.setRGB(px, py, (r << 16) | (gr << 8) | b);
            }
        }
        return photo;
    }

    /** White paper of a line image made transparent (ink darkens what is under it), so ruling shows through. */
    private static BufferedImage transparentPaper(BufferedImage line) {
        BufferedImage out = new BufferedImage(line.getWidth(), line.getHeight(), BufferedImage.TYPE_INT_ARGB);
        for (int y = 0; y < line.getHeight(); y++) {
            for (int x = 0; x < line.getWidth(); x++) {
                int v = line.getRGB(x, y) & 0xFF;
                out.setRGB(x, y, ((255 - v) << 24) | (v << 16) | (v << 8) | v);
            }
        }
        return out;
    }
}
