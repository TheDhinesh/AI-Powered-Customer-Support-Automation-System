# ABC Technologies - Technical Manual

This guide lists solutions for application errors, installation problems, login errors, and configuration issues.

## Document and File Uploads

### Why does my application crash whenever I upload a file?
A crash during file uploads is typically caused by one of the following factors. Follow these troubleshooting steps to resolve the issue:
1. **File Size Limit**: The maximum allowable file size for uploads is **10 MB**. If your file exceeds 10 MB, the system security module will immediately terminate the upload process, causing an application error or crash. Compressing or resizing your files to bring them under 10 MB will resolve this issue.
2. **Supported Formats**: Make sure your file extension is in the supported whitelist: `.pdf`, `.docx`, `.png`, `.jpg`, `.xls`, or `.xlsx`. Uploading other formats will result in a connection termination.
3. **Browser Cache**: Sometimes corrupted cache files cause upload issues. Clear your browser cache and cookies, then reload the page and retry the upload.
4. **Network Timeout**: If you are on a slow connection, the upload request might exceed the default 30-second server timeout. Try connecting to a faster or more stable network to ensure files upload before the timeout is triggered.
