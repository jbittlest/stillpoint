/**
 * Read failures of the clip (the file was moved, is still copying, its card was removed, iCloud evicted it): the
 * classification, retry and test hook live in mp4.ts (which must stay importable by Node on its own); this module is
 * the import point for the rest of the app.
 */
export { FileReadError, READ_ERROR_NAMES, READ_RETRY_DELAYS, checkReadFault, injectReadFault, isRawReadError, isReadFailure, withReadRetry } from './mp4';
