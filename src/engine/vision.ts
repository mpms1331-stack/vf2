import JSZip from 'jszip';
import {ACTIVE_CATEGORY_IDS, CATEGORY_BY_ID, LabImage} from '../types';

/**
 * Calcula hash perceptual dHash (64 bits em hex) a partir de um elemento de imagem ou canvas.
 * Permite agrupar quadros quase idênticos antes da divisão 70/20/10 para evitar vazamento de dados.
 */
export function computeDHashFromSource(
  source: HTMLImageElement | HTMLCanvasElement | HTMLVideoElement,
): string {
  const hashSize = 8;
  const canvas = document.createElement('canvas');
  canvas.width = hashSize + 1;
  canvas.height = hashSize;
  const ctx = canvas.getContext('2d', {willReadFrequently: true});
  if (!ctx) return '';

  ctx.drawImage(source, 0, 0, hashSize + 1, hashSize);
  const {data} = ctx.getImageData(0, 0, hashSize + 1, hashSize);

  const gray: number[] = [];
  for (let i = 0; i < data.length; i += 4) {
    gray.push(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
  }

  let hex = '';
  let nibble = 0;
  let bitPos = 0;
  for (let row = 0; row < hashSize; row++) {
    for (let col = 0; col < hashSize; col++) {
      const left = gray[row * (hashSize + 1) + col];
      const right = gray[row * (hashSize + 1) + col + 1];
      nibble = (nibble << 1) | (right > left ? 1 : 0);
      bitPos++;
      if (bitPos === 4) {
        hex += nibble.toString(16);
        nibble = 0;
        bitPos = 0;
      }
    }
  }
  return hex;
}

export function hammingDistanceHex(a: string, b: string): number {
  if (!a || !b || a.length !== b.length) return 64;
  let dist = 0;
  for (let i = 0; i < a.length; i++) {
    let xor = parseInt(a[i], 16) ^ parseInt(b[i], 16);
    while (xor > 0) {
      dist += xor & 1;
      xor >>= 1;
    }
  }
  return dist;
}

/**
 * Carrega um dataURL em HTMLImageElement de forma assíncrona.
 */
export function loadImageElement(dataUrl: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Falha ao decodificar imagem.'));
    img.src = dataUrl;
  });
}

/**
 * Agrupa imagens visualmente quase idênticas (distância de Hamming <= 6)
 * e divide os clusters em 70% treino / 20% validação / 10% teste sem vazamento.
 */
export function assignYoloSplits(images: LabImage[]): {
  train: LabImage[];
  val: LabImage[];
  test: LabImage[];
} {
  const eligible = images.filter((img) => {
    if (!ACTIVE_CATEGORY_IDS.has(img.categoryId)) return false;
    if (img.isNormal) return true;
    return img.annotations.some((box) => {
      const cat = CATEGORY_BY_ID[box.categoryId];
      return Boolean(cat && cat.yoloClassId !== null);
    });
  });
  const byCategory = new Map<number, LabImage[]>();
  for (const img of eligible) {
    const list = byCategory.get(img.categoryId) || [];
    list.push(img);
    byCategory.set(img.categoryId, list);
  }

  const train: LabImage[] = [];
  const val: LabImage[] = [];
  const test: LabImage[] = [];

  for (const catImages of byCategory.values()) {
    const clusters: LabImage[][] = [];
    const clusterHashes: string[] = [];

    for (const img of catImages) {
      let placed = false;
      if (img.dhash) {
        for (let i = 0; i < clusterHashes.length; i++) {
          if (hammingDistanceHex(img.dhash, clusterHashes[i]) <= 6) {
            clusters[i].push(img);
            placed = true;
            break;
          }
        }
      }
      if (!placed) {
        clusters.push([img]);
        clusterHashes.push(img.dhash);
      }
    }

    const total = catImages.length;
    const targetTrain = Math.max(1, Math.round(total * 0.7));
    const targetVal = total >= 3 ? Math.max(1, Math.round(total * 0.2)) : 0;

    let tr = 0;
    let vl = 0;
    for (const cluster of clusters) {
      if (tr < targetTrain) {
        train.push(...cluster);
        tr += cluster.length;
      } else if (vl < targetVal) {
        val.push(...cluster);
        vl += cluster.length;
      } else {
        test.push(...cluster);
      }
    }
  }

  if (val.length === 0 && train.length > 1) {
    val.push(train.pop()!);
  }

  return {train, val, test};
}

/**
 * Gera um pacote ZIP pronto no padrão oficial Ultralytics YOLO (70/20/10)
 * para uso direto na pasta dataset/ do VISION FABRIC AI Desktop Windows.
 */
export async function buildYoloDatasetZip(images: LabImage[]): Promise<{
  blob: Blob;
  trainCount: number;
  valCount: number;
  testCount: number;
}> {
  const {train, val, test} = assignYoloSplits(images);
  if (train.length === 0) {
    throw new Error(
      'Nenhuma imagem elegível encontrada. Cadastre imagens normais ou imagens defeituosas com caixas anotadas.',
    );
  }

  const zip = new JSZip();
  const root = zip.folder('dataset')!;

  const addSplit = (splitName: 'train' | 'val' | 'test', list: LabImage[]) => {
    const imgDir = root.folder(`images/${splitName}`)!;
    const lblDir = root.folder(`labels/${splitName}`)!;

    list.forEach((img, idx) => {
      const stem = `img_${splitName}_${String(idx + 1).padStart(4, '0')}`;
      const base64Data = img.dataUrl.split(',')[1] || '';
      imgDir.file(`${stem}.jpg`, base64Data, {base64: true});

      const lines: string[] = [];
      if (!img.isNormal) {
        for (const box of img.annotations) {
          const cat = CATEGORY_BY_ID[box.categoryId];
          if (cat && cat.yoloClassId !== null) {
            lines.push(
              `${cat.yoloClassId} ${box.xCenter.toFixed(6)} ${box.yCenter.toFixed(6)} ${box.width.toFixed(6)} ${box.height.toFixed(6)}`,
            );
          }
        }
      }
      // Imagens normais geram arquivo .txt vazio conforme especificação YOLO
      lblDir.file(`${stem}.txt`, lines.join('\n'));
    });
  };

  addSplit('train', train);
  addSplit('val', val);
  addSplit('test', test);

  const dataYaml = [
    '# Configuração oficial do dataset YOLO — VISION FABRIC AI v2.2.0 (Two-Class Inspection)',
    'path: ./dataset',
    'train: images/train',
    'val: images/val',
    'test: images/test',
    '',
    'nc: 2',
    'names:',
    '  0: Rasgo',
    '  1: Deformação',
    '',
  ].join('\n');

  root.file('data.yaml', dataYaml);

  const blob = await zip.generateAsync({type: 'blob'});
  return {
    blob,
    trainCount: train.length,
    valCount: val.length,
    testCount: test.length,
  };
}

/**
 * Extrai um vetor real de características visuais (36 dimensões) de uma região de imagem:
 * - Estatísticas RGB (média e desvio padrão)
 * - Luminância (média, desvio, proporção de pixels escuros e claros extremos)
 * - Gradientes Sobel horizontais, verticais e densidade de bordas (sensível a riscos, rasgos e furos)
 * - Grade espacial 3x3 de contraste local relativo ao fundo (sensível a manchas e deformações)
 */
export const FEATURE_VECTOR_SIZE = 28;

export function extractPatchFeatures(
  ctx: CanvasRenderingContext2D,
  sx: number,
  sy: number,
  sw: number,
  sh: number,
): number[] {
  const sampleSize = 24;
  const patchCanvas = document.createElement('canvas');
  patchCanvas.width = sampleSize;
  patchCanvas.height = sampleSize;
  const pCtx = patchCanvas.getContext('2d', {willReadFrequently: true});
  if (!pCtx) return new Array(FEATURE_VECTOR_SIZE).fill(0);

  pCtx.drawImage(ctx.canvas, sx, sy, Math.max(1, sw), Math.max(1, sh), 0, 0, sampleSize, sampleSize);
  const {data} = pCtx.getImageData(0, 0, sampleSize, sampleSize);
  const n = sampleSize * sampleSize;

  let sumR = 0, sumG = 0, sumB = 0, sumL = 0;
  const lum = new Float32Array(n);
  const rArr = new Float32Array(n);
  const gArr = new Float32Array(n);
  const bArr = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    rArr[i] = r;
    gArr[i] = g;
    bArr[i] = b;
    lum[i] = l;
    sumR += r;
    sumG += g;
    sumB += b;
    sumL += l;
  }

  const meanR = sumR / n;
  const meanG = sumG / n;
  const meanB = sumB / n;
  const meanL = sumL / n;

  let varR = 0, varG = 0, varB = 0, varL = 0;
  let darkRatio = 0, brightRatio = 0, chromaSum = 0;

  for (let i = 0; i < n; i++) {
    varR += (rArr[i] - meanR) ** 2;
    varG += (gArr[i] - meanG) ** 2;
    varB += (bArr[i] - meanB) ** 2;
    varL += (lum[i] - meanL) ** 2;
    if (lum[i] < meanL - 0.18) darkRatio++;
    if (lum[i] > meanL + 0.18) brightRatio++;
    chromaSum += Math.max(rArr[i], gArr[i], bArr[i]) - Math.min(rArr[i], gArr[i], bArr[i]);
  }

  // Gradientes Sobel simplificados (bordas horizontais, verticais e energia total)
  let gxSum = 0, gySum = 0, strongEdges = 0, gradCount = 0;
  for (let y = 1; y < sampleSize - 1; y++) {
    for (let x = 1; x < sampleSize - 1; x++) {
      const idx = y * sampleSize + x;
      const gx =
        -lum[idx - sampleSize - 1] + lum[idx - sampleSize + 1]
        - 2 * lum[idx - 1] + 2 * lum[idx + 1]
        - lum[idx + sampleSize - 1] + lum[idx + sampleSize + 1];
      const gy =
        -lum[idx - sampleSize - 1] - 2 * lum[idx - sampleSize] - lum[idx - sampleSize + 1]
        + lum[idx + sampleSize - 1] + 2 * lum[idx + sampleSize] + lum[idx + sampleSize + 1];
      const mag = Math.sqrt(gx * gx + gy * gy);
      gxSum += Math.abs(gx);
      gySum += Math.abs(gy);
      if (mag > 0.35) strongEdges++;
      gradCount++;
    }
  }

  // Contraste espacial 3x3 (9 células) + desvio padrão das 4 metades/quadrantes (4 valores)
  const cellMeans: number[] = [];
  const step = sampleSize / 3;
  for (let cy = 0; cy < 3; cy++) {
    for (let cx = 0; cx < 3; cx++) {
      let cSum = 0;
      let cCount = 0;
      for (let y = cy * step; y < (cy + 1) * step; y++) {
        for (let x = cx * step; x < (cx + 1) * step; x++) {
          cSum += lum[y * sampleSize + x];
          cCount++;
        }
      }
      cellMeans.push(cSum / Math.max(1, cCount) - meanL);
    }
  }

  const aspect = sw / Math.max(1, sh);
  const edgeRatio = gxSum / Math.max(0.001, gxSum + gySum);

  return [
    meanR,
    meanG,
    meanB,
    meanL,
    Math.sqrt(varR / n),
    Math.sqrt(varG / n),
    Math.sqrt(varB / n),
    Math.sqrt(varL / n),
    darkRatio / n,
    brightRatio / n,
    chromaSum / n,
    gxSum / Math.max(1, gradCount),
    gySum / Math.max(1, gradCount),
    strongEdges / Math.max(1, gradCount),
    edgeRatio,
    Math.min(aspect, 4) / 4,
    // 9 desvios de contraste espacial 3x3
    ...cellMeans,
    // Diferença centro vs borda (excelente para furos e manchas)
    cellMeans[4] - (cellMeans[0] + cellMeans[2] + cellMeans[6] + cellMeans[8]) / 4,
    // Assimetria horizontal e vertical
    Math.abs((cellMeans[0] + cellMeans[3] + cellMeans[6]) - (cellMeans[2] + cellMeans[5] + cellMeans[8])),
    Math.abs((cellMeans[0] + cellMeans[1] + cellMeans[2]) - (cellMeans[6] + cellMeans[7] + cellMeans[8])),
  ];
}
