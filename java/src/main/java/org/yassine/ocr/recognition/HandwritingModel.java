package org.yassine.ocr.recognition;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import tools.jackson.databind.json.JsonMapper;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Reads ONE line of handwriting with the CRNN trained in Python (model/crnn.onnx).
 * Loaded once; ONNX Runtime sessions are thread-safe, so all requests share it.
 */
@Component
public class HandwritingModel implements AutoCloseable {

    private static final Logger log = LoggerFactory.getLogger(HandwritingModel.class);

    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private final OrtSession.SessionOptions options = new OrtSession.SessionOptions();
    private final OrtSession session;
    private final ModelInfo info;
    private final LinePreprocessor preprocessor;
    private final CtcDecoder decoder;
    private final TextCorrector corrector;       // null = no correction
    private final LineSegmenter segmenter = new LineSegmenter();

    public HandwritingModel(@Value("${ocr.model-dir}") String modelDir) throws OrtException, IOException {
        long start = System.nanoTime();
        Path dir = Path.of(modelDir);
        this.info = JsonMapper.builder().build().readValue(dir.resolve("model_info.json").toFile(), ModelInfo.class);
        this.session = env.createSession(dir.resolve("crnn.onnx").toString(), options);
        this.preprocessor = new LinePreprocessor(info.height(), info.maxWidth(), info.downsample(), info.padTo());
        this.decoder = new CtcDecoder(info.charset(), info.blank());
        Path lexicon = dir.resolve("lexicon.txt");
        WordCorrector dictionary = info.correction() != null && Files.exists(lexicon)
                ? new WordCorrector(info.charset(), info.blank(), info.correction(), WordCorrector.loadLexicon(lexicon))
                : null;
        this.corrector = dictionary;
        log.info("Loaded handwriting model: {} characters, input height {}, dictionary {} in {} ms",
                info.charset().length(), info.height(),
                dictionary == null ? "off" : dictionary.size() + " words", (System.nanoTime() - start) / 1_000_000);
    }

    public Recognition readLine(BufferedImage image) throws OrtException {
        long t0 = System.nanoTime();
        LinePreprocessor.Input input = preprocessor.prepare(image);
        long t1 = System.nanoTime();

        float[][] logProbs;
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(input.data()), input.shape());
             OrtSession.Result result = session.run(Map.of(info.input(), tensor))) {
            float[][][] raw = (float[][][]) result.get(0).getValue();     // [steps][1][classes]
            logProbs = new float[raw.length][];
            for (int t = 0; t < raw.length; t++) {
                logProbs[t] = raw[t][0];
            }
        }
        long t2 = System.nanoTime();

        CtcDecoder.Decoded decoded = decoder.decode(logProbs, input.outputSteps());
        List<Recognition.Character> characters = new ArrayList<>();
        for (int i = 0; i < decoded.text().length(); i++) {
            characters.add(new Recognition.Character(
                    String.valueOf(decoded.text().charAt(i)), decoded.confidences().get(i)));
        }
        double confidence = decoded.confidences().stream().mapToDouble(Double::doubleValue).average().orElse(0);

        TextCorrector.Result corrected = corrector == null
                ? new TextCorrector.Result(decoded.text(), List.of())
                : corrector.correct(logProbs, input.outputSteps());
        long t3 = System.nanoTime();
        return new Recognition(corrected.text(), decoded.text(), confidence, characters, corrected.changes(),
                (t1 - t0) / 1_000_000, (t2 - t1) / 1_000_000, (t3 - t2) / 1_000_000);
    }

    /** A photo of a page: cut it into lines, read each one. */
    public PageRecognition readPage(BufferedImage photo) throws OrtException {
        long t0 = System.nanoTime();
        LineSegmenter.Result segmented = segmenter.segment(photo);
        long t1 = System.nanoTime();
        List<PageRecognition.Line> lines = new ArrayList<>();
        StringBuilder text = new StringBuilder();
        for (LineSegmenter.Line line : segmented.lines()) {
            Recognition recognition = readLine(line.image());
            if (recognition.text().isBlank()) {
                continue;                                  // a smudge the model sees no letters in
            }
            lines.add(new PageRecognition.Line(line.corners(), recognition));
            text.append(text.isEmpty() ? "" : "\n").append(recognition.text());
        }
        return new PageRecognition(text.toString(), lines, segmented.skewDegrees(),
                (t1 - t0) / 1_000_000, (System.nanoTime() - t0) / 1_000_000);
    }

    public ModelInfo info() {
        return info;
    }

    @Override
    public void close() throws OrtException {
        session.close();
        options.close();
    }
}
