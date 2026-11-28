# syntax=docker/dockerfile:1
# Handwriting OCR: Spring Boot + ONNX Runtime, with the trained model baked in.
#   docker build -t handwriting-ocr .
#   docker run -p 8080:8080 handwriting-ocr        ->  http://localhost:8080

# ---- 1. build the jar ----------------------------------------------------------------------------
FROM maven:3.9-eclipse-temurin-21 AS build
WORKDIR /build
COPY java/pom.xml .
COPY java/src ./src
# Tests run in CI (they need samples/ and the whole repo); the image only needs the app.
# The cache mount keeps downloaded libraries between builds, so rebuilds don't download them again.
RUN --mount=type=cache,target=/root/.m2 mvn -B --no-transfer-progress package -DskipTests

# ---- 2. run it -----------------------------------------------------------------------------------
FROM eclipse-temurin:21-jre
WORKDIR /app
COPY --from=build /build/target/handwriting-ocr-1.0.0.jar app.jar
# only what the app reads at runtime: the network, its settings, the dictionary
COPY model/crnn.onnx model/model_info.json model/lexicon.txt ./model/
RUN useradd --system --uid 10001 ocr
USER ocr
EXPOSE 8080
ENV JAVA_TOOL_OPTIONS="-XX:MaxRAMPercentage=75"
ENTRYPOINT ["java", "-jar", "app.jar", "--ocr.model-dir=/app/model"]
