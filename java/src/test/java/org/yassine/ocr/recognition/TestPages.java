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
        List<BufferedImage> lines = new ArrayList<>();
        for (String f : files) lines.add(line(f));
        int w = lines.stream().mapToInt(BufferedImage::getWidth).max().orElse(0) + 450;
        int h = 520 + lines.size() * (LINE_HEIGHT + gap);

        BufferedImage flat = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = flat.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, w, h);
        int y = 260;
        for (BufferedImage line : lines) {
            g.drawImage(line, 180, y, null);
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
}
