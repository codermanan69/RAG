import { PDFParse } from 'pdf-parse';
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import fs from 'fs';
import dotenv from 'dotenv';
dotenv.config();
import { MistralAIEmbeddings } from '@langchain/mistralai'; 

if (!process.env.MISTRAL_API_KEY) {
    console.error("Error: MISTRAL_API_KEY is missing in .env file.");
    process.exit(1);
}

let dataBuffer = fs.readFileSync('./story.pdf');
const parser = new PDFParse({
    data: dataBuffer
});
const data = await parser.getText();
const pdfText = typeof data?.text === 'string' ? data.text : (typeof data === 'string' ? data : '');

const embeddings = new MistralAIEmbeddings({
    apiKey: process.env.MISTRAL_API_KEY,
    model: "mistral-embed"
});

const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 200,
    chunkOverlap: 0,
});

const chunks = await splitter.splitText(pdfText);

console.log(`Extracted ${chunks.length} chunks from story.pdf. Fetching embeddings...`);

try {
    const docs = await embeddings.embedDocuments(chunks);
    console.log("Embeddings generated successfully:", docs);
} catch (error) {
    if (error?.statusCode === 401 || error?.message?.includes("401") || error?.body?.includes("Unauthorized")) {
        console.error("\n[Error 401 Unauthorized]: The provided MISTRAL_API_KEY is invalid, expired, or unauthorized.");
        console.error("Please update your MISTRAL_API_KEY in .env with a valid API key from https://console.mistral.ai/\n");
    } else {
        throw error;
    }
}