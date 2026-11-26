package org.yassine.ocr.recognition;

import java.awt.image.BufferedImage;
import java.awt.image.Raster;

/**
 * Turns a photo of ONE line of handwriting into the model's input, exactly like python/ocr_model.py:
 *   grayscale -> resize to height 64 (Pillow-compatible bilinear) -> cap width -> invert -> /255 -> pad width.
 * Any difference here silently lowers accuracy, so it is tested against Python's reference samples.
 */
public class LinePreprocessor {

    private final int height;
    private final int maxWidth;
    private final int downsample;
    private final int padTo;

    public record Input(float[] data, long[] shape, int outputSteps) {}

    public LinePreprocessor(int height, int maxWidth, int downsample, int padTo) {
        this.height = height;
        this.maxWidth = maxWidth;
        this.downsample = downsample;
        this.padTo = padTo;
    }

    public Input prepare(BufferedImage image) {
        int[] gray = toGray(image);
        int w = image.getWidth();
        int h = image.getHeight();

        // Python: max(downsample, round(w * 64 / h)), then min(..., maxWidth). Math.rint = Python's round()
        int newWidth = (int) Math.max(downsample, Math.rint((double) w * height / h));
        newWidth = Math.min(newWidth, maxWidth);
        int[] resized = PillowResize.bilinear(gray, w, h, newWidth, height);

        int paddedWidth = (newWidth + padTo - 1) / padTo * padTo;
        float[] data = new float[height * paddedWidth];           // zeros = empty paper
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < newWidth; x++) {
                data[y * paddedWidth + x] = (255 - resized[y * newWidth + x]) / 255f;   // ink bright, paper dark
            }
        }
        return new Input(data, new long[]{1, 1, height, paddedWidth}, newWidth / downsample);
    }

    /**
     * 8-bit gray values, the way Pillow's convert("L") computes them.
     * Gray images: the raw stored values. Do NOT use getRGB() for them: Java would convert
     * gray -> sRGB through a color profile and change the numbers.
     */
    static int[] toGray(BufferedImage image) {
        int w = image.getWidth();
        int h = image.getHeight();
        int[] gray = new int[w * h];
        if (image.getType() == BufferedImage.TYPE_BYTE_GRAY) {
            Raster raster = image.getRaster();
            raster.getSamples(0, 0, w, h, 0, gray);
            return gray;
        }
        int[] argb = image.getRGB(0, 0, w, h, null, 0, w);
        for (int i = 0; i < argb.length; i++) {
            int p = argb[i];
            int r = (p >> 16) & 0xFF;
            int g = (p >> 8) & 0xFF;
            int b = p & 0xFF;
            // Pillow's ITU-R 601-2 luma in fixed point: L = R*299/1000 + G*587/1000 + B*114/1000
            gray[i] = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16;
        }
        return gray;
    }
}
