import { CommonModule } from '@angular/common';
import { HttpClient } from '@angular/common/http';
import { Component, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { finalize } from 'rxjs';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.component.html',
  styleUrl: './app.component.scss'
})
export class AppComponent {
  title = 'AI PDF Search';
  question = '';
  answer = '';
  sources: any[] = [];
  status = 'Please Upload PDF';
  loading = false;
  apiUrl = 'https://ai-pdf-chat-f0q6.onrender.com';
  messages: any[] = [];
  asking = false;
  files: any[] = [];
  isDragging = false;

  constructor(private http: HttpClient) {
    this.loadFiles();
    const saved = localStorage.getItem('chatMessages');
    if (saved) this.messages = JSON.parse(saved);
  }


  private loadFiles() {
    this.http.get<any>(`${this.apiUrl}/files`).subscribe({
      next: (res) => this.files = res.files ?? []
    });
  }

  public onFileUpload(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (file) this.uploadFile(file);
  }

  public onDragOver(event: DragEvent): void {
    event.preventDefault();
    this.isDragging = true;
  }

  public onDragLeave(event: DragEvent): void {
    if (event.currentTarget === event.target) this.isDragging = false;
  }

  public onFileDrop(event: DragEvent): void {
    event.preventDefault();
    this.isDragging = false;
    const file = event.dataTransfer?.files[0];
    if (file) this.uploadFile(file);
  }

  private uploadFile(file: File): void {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      this.status = 'Please select a PDF file only.';
      return;
    }

    const form = new FormData();
    form.append('file', file);
    this.status = 'Uploading';
    this.loading = true;
    this.http.post<any>(`${this.apiUrl}/upload-pdf`, form)
      .pipe(finalize(() => {
        this.loading = false;
      }))
      .subscribe({
        next: (res: any) => {
          this.status = `Uploaded successfully | Pages: ${res.pages} | Characters: ${res.characters} | Chunks: ${res.total_chunks}`;
          this.loadFiles();
        }, error: (error: any) => {
          console.error(error);
          const detail = error.error?.detail ?? `HTTP ${error.status}`;
          this.status = `Upload failed: ${detail}`;
        }
      })
  }


  public ask() {
    if (!this.question.trim() || this.asking) return;
    const q = this.question;
    this.question = '';
    this.asking = true;
    const prev = this.messages.length ? this.messages[this.messages.length - 1].question : '';
    this.messages.push({ question: q, answer: 'Thinking...', sources: [] });
    const msg = this.messages[this.messages.length - 1];

    this.http.get<any>(`${this.apiUrl}/ask`, { params: { input: q, prev } })
      .pipe(finalize(() => {
        this.asking = false;
      }))
      .subscribe({
        next: (data: any) => {
          msg.answer = (data.answer ?? data.error ?? 'No answer').replace(/\*\*/g, '');
          msg.sources = data.sources ?? [];
          localStorage.setItem('chatMessages', JSON.stringify(this.messages));
        }, error: (error: any) => {
          console.error(error);
          msg.answer = error.error?.detail ?? `Backend request failed (HTTP ${error.status})`;
          localStorage.setItem('chatMessages', JSON.stringify(this.messages));
        }
      })
  }

  public deleteFile(name: string) {
    this.loading = true;
    this.http.delete<any>(`${this.apiUrl}/files/${encodeURIComponent(name)}`)
      .pipe(finalize(() => {
        this.loading = false;
      }))
      .subscribe({
        next: () => this.loadFiles()
      });
  }

  public clearChat() {
    this.messages = [];
    localStorage.removeItem('chatMessages');
  }

  public format(text: string): string {
    if (!text) return '';
    let t = text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
    t = t.replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
    t = t.replace(/^\s*\*\s+/gm, '• ');
    t = t.replace(/^\s*-\s+/gm, '• ');
    return t;
  }


}
