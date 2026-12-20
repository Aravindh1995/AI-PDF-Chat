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
  status = 'Upload PDF first';
  loading = false;
  apiUrl = 'http://127.0.0.1:8000';

  constructor(private http: HttpClient) { }

  public onFileUpload(event: any) {
    const file = event.target.files[0];
    if (!file) return;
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
        }, error: (error: any) => {
          console.error(error);
        }
      })
  }


  public ask() {
    if (!this.question.trim()) return;
    this.loading = true;
    this.answer = '';
    this.http.get<any>(`${this.apiUrl}/ask`, { params: { input: this.question } })
      .pipe(finalize(() => {
        this.loading = false;
      }))
      .subscribe({
        next: (data: any) => {
          // console.log('data', data);
          this.answer = data.answer;
        }, error: (error: any) => {
          console.error(error);
          this.answer = 'Error calling backend';
        }
      })
  }



}
