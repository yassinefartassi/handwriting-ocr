package org.yassine.ocr.recognition;

/**
 * Bilinear resize that reproduces Pillow's Image.resize(size, BILINEAR) on 8-bit gray images.
 * When shrinking, Pillow widens the filter so every source pixel contributes (antialiasing);
 * Java's Graphics2D bilinear only reads the 4 nearest pixels and gives different values.
 * Separable: horizontal pass, then vertical pass, rounding to 0..255 in between (like Pillow).
 */
final class PillowResize {

    private PillowResize() {
    }

    static int[] bilinear(int[] src, int inW, int inH, int outW, int outH) {
        Filter fx = Filter.of(inW, outW);
        int[] horizontal = new int[outW * inH];
        for (int y = 0; y < inH; y++) {
            int row = y * inW;
            for (int x = 0; x < outW; x++) {
                double sum = 0;
                double[] w = fx.weights[x];
                int start = fx.start[x];
                for (int i = 0; i < w.length; i++) {
                    sum += w[i] * src[row + start + i];
                }
                horizontal[y * outW + x] = toByte(sum);
            }
        }

        Filter fy = Filter.of(inH, outH);
        int[] out = new int[outW * outH];
        for (int y = 0; y < outH; y++) {
            double[] w = fy.weights[y];
            int start = fy.start[y];
            for (int x = 0; x < outW; x++) {
                double sum = 0;
                for (int i = 0; i < w.length; i++) {
                    sum += w[i] * horizontal[(start + i) * outW + x];
                }
                out[y * outW + x] = toByte(sum);
            }
        }
        return out;
    }

    private static int toByte(double v) {
        int i = (int) (v + 0.5);
        return i < 0 ? 0 : Math.min(i, 255);
    }

    /** Pillow's precompute_coeffs() for the triangle (bilinear) filter. */
    private static final class Filter {
        final int[] start;
        final double[][] weights;

        private Filter(int[] start, double[][] weights) {
            this.start = start;
            this.weights = weights;
        }

        static Filter of(int inSize, int outSize) {
            double scale = (double) inSize / outSize;
            double filterScale = Math.max(scale, 1.0);    // shrinking -> wider filter
            double support = filterScale;                  // bilinear radius 1, stretched
            int[] start = new int[outSize];
            double[][] weights = new double[outSize][];
            for (int o = 0; o < outSize; o++) {
                double center = (o + 0.5) * scale;
                int min = Math.max((int) (center - support + 0.5), 0);
                int max = Math.min((int) (center + support + 0.5), inSize);
                double[] w = new double[max - min];
                double sum = 0;
                for (int i = 0; i < w.length; i++) {
                    w[i] = Math.max(0.0, 1.0 - Math.abs((i + min - center + 0.5) / filterScale));
                    sum += w[i];
                }
                for (int i = 0; i < w.length; i++) {
                    w[i] /= sum;
                }
                start[o] = min;
                weights[o] = w;
            }
            return new Filter(start, weights);
        }
    }
}
